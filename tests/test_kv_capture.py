from __future__ import annotations

import numpy as np
import pytest
from tinygrad import Tensor, TinyJit, UOp, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.engine.kv import KVArena, _to_raw_np

def _assert_masked_eq(a: np.ndarray, b: np.ndarray, mask: np.ndarray, *, exact: bool = True) -> None:
  if exact: assert np.array_equal(a[mask], b[mask])
  else: assert np.allclose(a[mask], b[mask], atol=0.0, rtol=0.0)

def test_block_table_padding_and_conv_offs() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  arena = KVArena(cfg, max_slots=2, num_blocks=10, max_blocks_per_slot=4, block_size=4, kv_dtype=dtypes.float32)
  assert arena.bt_pad == 8 and arena.bt_cols == 12
  assert arena.block_table.shape == (2, 12) and arena.staging_block_table.shape == (1, 12)
  assert arena._full_pos.shape == (12 * 4,) and arena._conv_offs.shape == (1, 1, cfg.sconv_kernel_size - 1)
  arena.set_slot_blocks(0, [1, 2, 3, 4])
  arena.set_staging_blocks([5, 6, 7])
  assert arena.block_table[0].numpy().tolist() == [1, 2, 3, 4] + [0] * 8
  assert arena.staging_block_table[0].numpy().tolist() == [5, 6, 7] + [0] * 9
  with pytest.raises(ValueError): arena.set_slot_blocks(0, [1, 2, 3, 4, 5])
  with pytest.raises(ValueError): arena.set_staging_blocks([1, 2, 3, 4, 5])

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
def test_tinyjit_captured_chunks_match_uncaptured(kv_dtype) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  w, bs, q_cap = cfg.sliding_window_size, 4, 5
  a_jit = KVArena(cfg, max_slots=1, num_blocks=12, max_blocks_per_slot=8, block_size=bs, kv_dtype=kv_dtype)
  a_ref = KVArena(cfg, max_slots=1, num_blocks=12, max_blocks_per_slot=8, block_size=bs, kv_dtype=kv_dtype)
  blocks = [1, 2, 3, 4, 5, 6]
  a_jit.reset_staging()
  a_ref.reset_staging()
  a_jit.set_staging_blocks(blocks)
  a_ref.set_staging_blocks(blocks)

  # Fill staging rings with junk, then verify reset_staging zeros them
  a_jit.staging_swa_k[0].assign(Tensor.full_like(a_jit.staging_swa_k[0], 7.0)).realize()
  a_jit.staging_swa_v[0].assign(Tensor.full_like(a_jit.staging_swa_v[0], -7.0)).realize()
  a_jit.reset_staging()
  a_jit.set_staging_blocks(blocks)
  assert float(np.abs(_to_raw_np(a_jit.staging_swa_k[0]).astype(np.float32)).max()) == 0.0
  assert float(np.abs(_to_raw_np(a_jit.staging_swa_v[0]).astype(np.float32)).max()) == 0.0

  rng = np.random.default_rng(123)
  c_dim = int(a_jit.staging_conv[0][0].shape[1])
  nb_var = UOp.variable("nb_m1", 0, a_jit.bt_cols - 1)

  @TinyJit
  def run_chunk(
    ks: Tensor,
    vs: Tensor,
    kf: Tensor,
    vf: Tensor,
    xc: Tensor,
    pos: Tensor,
    cur: Tensor,
    nv: Tensor,
    nb: int | UOp,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    pids = a_jit.position_ids(1, q_cap, staging=True, pos=pos)
    c_out = a_jit.conv(0, 0, xc, staging=True, n_valid=nv)
    sk, sv, sd, sm = a_jit.swa(0, ks, vs, staging=True, cursor=cur, commit=True, pos=pos, n_valid=nv)
    fk, fv, fd, fm = a_jit.full(0, kf, vf, staging=True, n_blocks=nb + 1, pos=pos, n_valid=nv)
    return pids.realize(), c_out.realize(), sk.realize(), sv.realize(), sd.realize(), sm.realize(), fk.contiguous().realize(), fv.contiguous().realize(), fd.contiguous().realize(), fm.contiguous().realize()

  # 6 chunks: covers initial fill, partial padded chunk, wrapping ring cursor, growing n_blocks, and full chunk
  chunks = [4, 2, 5, 1, 5, 3]
  pos_val = 0
  for step, nv_val in enumerate(chunks):
    ks_np = rng.normal(0.0, 1.0, size=(1, cfg.swa_num_key_value_heads, q_cap, cfg.swa_head_dim)).astype(np.float32)
    vs_np = rng.normal(0.0, 0.5, size=(1, cfg.swa_num_key_value_heads, q_cap, cfg.swa_head_dim)).astype(np.float32)
    kf_np = rng.normal(0.0, 1.0, size=(1, cfg.num_key_value_heads, q_cap, cfg.head_dim)).astype(np.float32)
    vf_np = rng.normal(0.0, 0.5, size=(1, cfg.num_key_value_heads, q_cap, cfg.head_dim)).astype(np.float32)
    xc_np = rng.normal(0.0, 1.0, size=(1, c_dim, q_cap)).astype(np.float32)

    cur_val = pos_val % w
    nb_val = max(1, (pos_val + nv_val + bs - 1) // bs)
    pos_t = Tensor([pos_val], dtype=dtypes.int32)
    cur_t = Tensor([cur_val], dtype=dtypes.int32)
    nv_t = Tensor([nv_val], dtype=dtypes.int32)

    jp, jc, jsk, jsv, jsd, jsm, jfk, jfv, jfd, jfm = run_chunk(
      Tensor(ks_np), Tensor(vs_np), Tensor(kf_np), Tensor(vf_np), Tensor(xc_np),
      pos_t, cur_t, nv_t, nb_var.bind(nb_val - 1),
    )

    rp = a_ref.position_ids(1, nv_val, staging=True)
    rc = a_ref.conv(0, 0, Tensor(xc_np[:, :, :nv_val]), staging=True)
    rsk, rsv, rsd, rsm = a_ref.swa(0, Tensor(ks_np[:, :, :nv_val]), Tensor(vs_np[:, :, :nv_val]), staging=True, commit=True)
    rfk, rfv, rfd, rfm = a_ref.full(0, Tensor(kf_np[:, :, :nv_val]), Tensor(vf_np[:, :, :nv_val]), staging=True, n_blocks=nb_val)

    # Compare position ids and conv outputs on valid positions
    assert np.array_equal(jp.numpy()[:, :nv_val], rp.numpy())
    assert np.array_equal(jc.numpy()[:, :, : a_ref.conv_state_len + nv_val], rc.numpy())
    assert np.array_equal(a_jit.staging_conv[0][0].numpy(), a_ref.staging_conv[0][0].numpy())

    # Compare SWA outputs (skip old ring slots when uncaptured had no prior tokens)
    jsm_np, rsm_np = jsm.numpy()[:, :, :nv_val, :], rsm.numpy()
    jsk_np, jsv_np = jsk.numpy(), jsv.numpy()
    rsk_np, rsv_np = rsk.numpy(), rsv.numpy()
    jsd_np, rsd_np = jsd.numpy()[:, :, :nv_val, :], rsd.numpy()
    if nv_val == 1:
      # Captured returns (1, h, w + q_cap, d); uncaptured returns (1, h, w, d) in ring order
      assert jsk_np.shape[2] == w + q_cap and rsk_np.shape[2] == w
      # Check valid (key, age) pairs match between captured (old ring + self[0]) and uncaptured (ring after write)
      ref_map = {}
      for col in range(w):
        if rsm_np[0, 0, 0, col]:
          ref_map[int(rsd_np[0, 0, 0, col])] = (rsk_np[0, :, col, :], rsv_np[0, :, col, :])
      jit_map = {}
      for col in range(w + nv_val):
        if jsm_np[0, 0, 0, col]:
          jit_map[int(jsd_np[0, 0, 0, col])] = (jsk_np[0, :, col, :], jsv_np[0, :, col, :])
      assert set(jit_map.keys()) == set(ref_map.keys())
      for age in ref_map:
        assert np.array_equal(jit_map[age][0], ref_map[age][0])
        assert np.array_equal(jit_map[age][1], ref_map[age][1])
    else:
      if step == 0:
        assert not jsm_np[:, :, :, :w].any()
        jsk_s, jsv_s, jsd_s, jsm_s = jsk_np[:, :, w : w + nv_val, :], jsv_np[:, :, w : w + nv_val, :], jsd_np[:, :, :, w : w + nv_val], jsm_np[:, :, :, w : w + nv_val]
      else:
        jsk_s, jsv_s, jsd_s, jsm_s = jsk_np[:, :, : w + nv_val, :], jsv_np[:, :, : w + nv_val, :], jsd_np[:, :, :, : w + nv_val], jsm_np[:, :, :, : w + nv_val]
      assert np.array_equal(jsm_s, rsm_np)
      for qi in range(nv_val):
        vm = jsm_s[0, 0, qi]
        assert np.array_equal(jsd_s[0, 0, qi, vm], rsd_np[0, 0, qi, vm])
        assert np.array_equal(jsk_s[0, :, vm, :], rsk_np[0, :, vm, :])
        assert np.array_equal(jsv_s[0, :, vm, :], rsv_np[0, :, vm, :])

    # Compare Full KV outputs on valid keys
    jfk_np, jfv_np = jfk[:, :, : nb_val * bs, :].numpy(), jfv[:, :, : nb_val * bs, :].numpy()
    jfd_np, jfm_np = jfd[:, :, :nv_val, : nb_val * bs].numpy(), jfm[:, :, :nv_val, : nb_val * bs].numpy()
    rfk_np, rfv_np, rfd_np, rfm_np = rfk.numpy(), rfv.numpy(), rfd.numpy(), rfm.numpy()
    assert np.array_equal(jfm_np, rfm_np)
    assert np.array_equal(jfd_np, rfd_np)
    for qi in range(nv_val):
      vm = jfm_np[0, 0, qi]
      assert np.array_equal(jfk_np[0, :, vm, :], rfk_np[0, :, vm, :])
      assert np.array_equal(jfv_np[0, :, vm, :], rfv_np[0, :, vm, :])

    a_ref.advance(nv_val, staging=True)
    pos_val += nv_val

  # Verify final raw ring buffers match bit-for-bit
  assert np.array_equal(_to_raw_np(a_jit.staging_swa_k[0]), _to_raw_np(a_ref.staging_swa_k[0]))
  assert np.array_equal(_to_raw_np(a_jit.staging_swa_v[0]), _to_raw_np(a_ref.staging_swa_v[0]))

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
def test_split_commit_swa_write_read_full_and_large_chunk_ring(kv_dtype) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  arena = KVArena(cfg, max_slots=1, num_blocks=8, max_blocks_per_slot=4, block_size=4, kv_dtype=kv_dtype)
  arena.reset_staging()
  arena.set_staging_blocks([1, 2, 3, 4])
  rng = np.random.default_rng(77)

  # Chunk larger than swa_window with n_valid < q_len and n_valid > swa_window
  q_len, nv_val, cur_val = 10, 8, 2
  k = rng.normal(0.0, 1.0, size=(1, cfg.swa_num_key_value_heads, q_len, cfg.swa_head_dim)).astype(np.float32)
  v = rng.normal(0.0, 0.5, size=(1, cfg.swa_num_key_value_heads, q_len, cfg.swa_head_dim)).astype(np.float32)
  pos_t = Tensor([0], dtype=dtypes.int32)
  cur_t = Tensor([cur_val], dtype=dtypes.int32)
  nv_t = Tensor([nv_val], dtype=dtypes.int32)

  # commit=False does not mutate ring; commit_swa(encoded=False) matches commit_swa(encoded=True)
  arena.swa(0, Tensor(k), Tensor(v), staging=True, cursor=cur_t, commit=False, pos=pos_t, n_valid=nv_t)
  assert float(np.abs(_to_raw_np(arena.staging_swa_k[0]).astype(np.float32)).max()) == 0.0

  kq, vq = arena.encode_kv(Tensor(k), Tensor(v))
  arena.commit_swa(0, kq, vq, staging=True, cursor=cur_t, n_valid=nv_t, encoded=True)
  ring_enc = _to_raw_np(arena.staging_swa_k[0])

  arena.reset_staging()
  arena.commit_swa(0, Tensor(k), Tensor(v), staging=True, cursor=cur_t, n_valid=nv_t, encoded=False)
  ring_raw = _to_raw_np(arena.staging_swa_k[0])
  assert np.array_equal(ring_enc, ring_raw)

  # Expected ring contents: tokens 0..7 written starting at cur=2, so slots 2..5 hold 6,7,2,3 and slots 0..1 hold 4,5
  kq_np = _to_raw_np(kq)
  expected_idx = [4, 5, 6, 7, 2, 3]
  for col, src_i in enumerate(expected_idx):
    assert np.array_equal(ring_raw[0, :, col, :], kq_np[0, :, src_i, :])

  # Verify set_conv_state
  st = rng.normal(size=(1, int(arena.staging_conv[0][0].shape[1]), cfg.sconv_kernel_size - 1)).astype(np.float32)
  arena.set_conv_state(0, 0, Tensor(st), staging=True)
  assert np.array_equal(arena.staging_conv[0][0].numpy(), st)

  # Verify write_full + read_full standalone
  kf = rng.normal(0.0, 1.0, size=(1, cfg.num_key_value_heads, 3, cfg.head_dim)).astype(np.float32)
  vf = rng.normal(0.0, 0.5, size=(1, cfg.num_key_value_heads, 3, cfg.head_dim)).astype(np.float32)
  kfq, vfq = arena.write_full(0, Tensor(kf), Tensor(vf), staging=True, pos=Tensor([0], dtype=dtypes.int32), n_valid=Tensor([3], dtype=dtypes.int32))
  q_pos = arena.position_ids(1, 3, staging=True, pos=Tensor([0], dtype=dtypes.int32))
  kr, vr, rd, vm = arena.read_full(0, q_pos, dtypes.float32, staging=True, n_blocks=1, pos=Tensor([0], dtype=dtypes.int32))
  dk, dv = arena.decode_kv(kfq, vfq, dtypes.float32)
  assert np.array_equal(kr[:, :, :3, :].numpy(), dk.numpy())
  assert np.array_equal(vr[:, :, :3, :].numpy(), dv.numpy())
  assert rd.shape == (1, 1, 3, 4) and vm.numpy()[0, 0, 2, :3].all() and not vm.numpy()[0, 0, 2, 3]

def test_dummy_block_0_isolation() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  arena = KVArena(cfg, max_slots=1, num_blocks=6, max_blocks_per_slot=4, block_size=4, kv_dtype=dtypes.float32)
  arena.reset_staging()
  arena.set_staging_blocks([1, 2, 3, 4])
  rng = np.random.default_rng(55)

  # Pre-fill block 2 with sentinel values
  sentinel = rng.normal(10.0, 1.0, size=(2, cfg.num_key_value_heads, 4, cfg.head_dim)).astype(np.float32)
  arena.full_pools[0][2].assign(Tensor(sentinel)).realize()

  # Write 2 valid tokens + 4 padding tokens starting at pos=2 (crosses into block 2 if unmasked!)
  k = rng.normal(-5.0, 0.5, size=(1, cfg.num_key_value_heads, 6, cfg.head_dim)).astype(np.float32)
  v = rng.normal(-3.0, 0.5, size=(1, cfg.num_key_value_heads, 6, cfg.head_dim)).astype(np.float32)
  arena.write_full(0, Tensor(k), Tensor(v), staging=True, pos=Tensor([2], dtype=dtypes.int32), n_valid=Tensor([2], dtype=dtypes.int32))

  # Valid tokens landed in block 1 offsets 2..3
  assert np.array_equal(arena.full_pools[0][1, 0, :, 2:4, :].numpy(), k[0, :, 0:2, :])
  assert np.array_equal(arena.full_pools[0][1, 1, :, 2:4, :].numpy(), v[0, :, 0:2, :])
  # Block 2 sentinel completely untouched!
  assert np.array_equal(arena.full_pools[0][2].numpy(), sentinel)
  # Padding tokens landed in dummy block 0 (offsets 4..7 % 4 == 0..3)
  assert np.array_equal(arena.full_pools[0][0, 0, :, 0:4, :].numpy(), k[0, :, 2:6, :])
  assert np.array_equal(arena.full_pools[0][0, 1, :, 0:4, :].numpy(), v[0, :, 2:6, :])

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
@pytest.mark.parametrize("pos_len", [10, 8])  # 10 -> partial block (rem=2), 8 -> exact block boundary (rem=0)
def test_packed_snapshot_roundtrip_bitexact(kv_dtype, pos_len: int) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  bs = 4
  a = KVArena(cfg, max_slots=2, num_blocks=12, max_blocks_per_slot=6, block_size=bs, kv_dtype=kv_dtype)
  b_sync = KVArena(cfg, max_slots=2, num_blocks=12, max_blocks_per_slot=6, block_size=bs, kv_dtype=kv_dtype)
  b_packed = KVArena(cfg, max_slots=2, num_blocks=12, max_blocks_per_slot=6, block_size=bs, kv_dtype=kv_dtype)
  rng = np.random.default_rng(999 + pos_len)

  src_blocks = [1, 2, 3]
  dst_blocks = [5, 6, 7]
  a.reset_staging()
  a.set_staging_blocks(src_blocks)
  for i in range(a.num_swa):
    sk = rng.normal(size=(1, cfg.swa_num_key_value_heads, cfg.sliding_window_size, cfg.swa_head_dim)).astype(np.float32)
    sv = rng.normal(size=(1, cfg.swa_num_key_value_heads, cfg.sliding_window_size, cfg.swa_head_dim)).astype(np.float32)
    a.staging_swa_k[i].assign(a._enc_k(Tensor(sk))).realize()
    a.staging_swa_v[i].assign(a._enc_v(Tensor(sv))).realize()
  for l_idx in range(len(a.schedule)):
    for c_idx in range(4):
      cs = rng.normal(size=tuple(int(x) for x in a.staging_conv[l_idx][c_idx].shape)).astype(np.float32)
      a.staging_conv[l_idx][c_idx].assign(Tensor(cs, dtype=dtypes.float32)).realize()
  for f in range(a.num_full):
    fk = rng.normal(size=(1, cfg.num_key_value_heads, pos_len, cfg.head_dim)).astype(np.float32)
    fv = rng.normal(size=(1, cfg.num_key_value_heads, pos_len, cfg.head_dim)).astype(np.float32)
    a.write_full(f, Tensor(fk), Tensor(fv), staging=True, pos=Tensor([0], dtype=dtypes.int32))
  a.staging_pos = pos_len
  a.staging_cursor = pos_len % cfg.sliding_window_size  # non-zero cursor rotation when pos_len % 6 != 0

  # take_snapshot oracle vs packed snapshot
  snap_sync = a.take_snapshot(staging=True)
  snap_packed = a.pack_snapshot(a.staging_pos, a.staging_cursor, src_blocks, staging=True)
  assert snap_packed.packed is not None and snap_packed.nbytes == snap_packed.packed.nbytes
  assert np.array_equal(snap_packed.swa_k, snap_sync.swa_k)
  assert np.array_equal(snap_packed.swa_v, snap_sync.swa_v)
  for l_idx in range(len(a.schedule)):
    for c_idx in range(4):
      assert np.array_equal(snap_packed.conv[l_idx][c_idx], snap_sync.conv[l_idx][c_idx])
  if pos_len % bs > 0:
    assert snap_packed.partial_kv is not None and snap_sync.partial_kv is not None
    assert np.array_equal(snap_packed.partial_kv, snap_sync.partial_kv)
  else:
    assert snap_packed.partial_kv is None and snap_sync.partial_kv is None

  # Compare load of packed snap vs load of unpacked snap
  b_sync.load_snapshot_to_staging(snap_sync, dst_blocks)
  b_packed.load_packed_snapshot(snap_packed, dst_blocks)

  assert b_packed.staging_pos == b_sync.staging_pos == pos_len
  assert b_packed.staging_cursor == b_sync.staging_cursor == 0
  assert np.array_equal(b_packed.staging_block_table.numpy(), b_sync.staging_block_table.numpy())
  for i in range(a.num_swa):
    assert np.array_equal(_to_raw_np(b_packed.staging_swa_k[i]), _to_raw_np(b_sync.staging_swa_k[i]))
    assert np.array_equal(_to_raw_np(b_packed.staging_swa_v[i]), _to_raw_np(b_sync.staging_swa_v[i]))
  for l_idx in range(len(a.schedule)):
    for c_idx in range(4):
      assert np.array_equal(b_packed.staging_conv[l_idx][c_idx].numpy(), b_sync.staging_conv[l_idx][c_idx].numpy())
  rem = pos_len % bs
  if rem > 0:
    pb = dst_blocks[pos_len // bs]
    for f in range(a.num_full):
      assert np.array_equal(_to_raw_np(b_packed.full_pools[f][pb, :, :, :rem, :]), _to_raw_np(b_sync.full_pools[f][pb, :, :, :rem, :]))

  # Also verify load_packed_snapshot works on an unpacked Snapshot (packed=None)
  b_sync.reset_staging()
  b_sync.load_packed_snapshot(snap_sync, dst_blocks)
  for i in range(a.num_swa):
    assert np.array_equal(_to_raw_np(b_sync.staging_swa_k[i]), _to_raw_np(b_packed.staging_swa_k[i]))
  if rem > 0:
    pb = dst_blocks[pos_len // bs]
    for f in range(a.num_full):
      assert np.array_equal(_to_raw_np(b_sync.full_pools[f][pb, :, :, :rem, :]), _to_raw_np(b_packed.full_pools[f][pb, :, :, :rem, :]))

  # Verify non-staging slot snapshot path as well
  a.join_staging(1)
  snap_slot_sync = a.take_snapshot(slot=1)
  snap_slot_packed = a.pack_snapshot(a._host_pos[1], a.cursor, a._host_bt[1], staging=False, slot=1)
  assert np.array_equal(snap_slot_packed.swa_k, snap_slot_sync.swa_k)
  assert np.array_equal(snap_slot_packed.swa_v, snap_slot_sync.swa_v)
  for l_idx in range(len(a.schedule)):
    for c_idx in range(4):
      assert np.array_equal(snap_slot_packed.conv[l_idx][c_idx], snap_slot_sync.conv[l_idx][c_idx])
