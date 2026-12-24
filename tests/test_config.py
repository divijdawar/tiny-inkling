from __future__ import annotations

import pytest

from tiny_inkling.config import Inkling2Config, Inkling2TextConfig

def test_real_inkling2_mini_defaults() -> None:
  cfg = Inkling2TextConfig()
  assert (cfg.num_hidden_layers, cfg.total_logical_layers, cfg.num_logical_swa_layers, cfg.num_logical_full_layers) == (24, 48, 40, 8)
  assert (cfg.vocab_size, cfg.unpadded_vocab_size) == (201024, 200058)
  sched = cfg.logical_schedule()
  assert [(s.phys_idx, s.pass_idx) for s in sched[:6]] == [(i, 0) for i in range(6)]
  assert [(s.phys_idx, s.pass_idx) for s in sched[6:18]] == [(i, 0) for i in range(6, 18)]
  assert [(s.phys_idx, s.pass_idx) for s in sched[18:30]] == [(i, 1) for i in range(6, 18)]
  assert [(s.phys_idx, s.pass_idx) for s in sched[30:42]] == [(i, 2) for i in range(6, 18)]
  assert [(s.phys_idx, s.pass_idx) for s in sched[42:48]] == [(i, 0) for i in range(18, 24)]
  assert [s.logical_idx for s in sched] == list(range(48))
  assert sorted({s.phys_idx for s in sched if not s.is_sliding}) == [5, 11, 17, 23]

def test_from_dict_nested_hf_config() -> None:
  raw = {
    "dtype": "bfloat16", "model_type": "inkling2_loop", "eos_token_id": 200006,
    "text_config": {
      "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024, "unpadded_vocab_size": 200058,
      "local_layer_ids": [i for i in range(24) if (i + 1) % 6 != 0],
      "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
    },
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
  }
  cfg = Inkling2Config.from_dict(raw)
  assert cfg.text_config.total_logical_layers == 48

def test_invalid_loop_boundaries_raise() -> None:
  with pytest.raises(ValueError): Inkling2TextConfig(loop_core_start=5, n_layers_per_attn_res_block=6)
  with pytest.raises(ValueError): Inkling2TextConfig(loop_num_passes=0)
