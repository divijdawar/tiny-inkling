from tiny_inkling.engine.kv import KVArena, Snapshot
from tiny_inkling.engine.kv_manager import BlockAllocator, KVManager, MatchResult, RadixTree, RequestState, SnapshotStore
from tiny_inkling.engine.planner import plan, plan_cut

_LAZY = {
  "DecodeRunner": "tiny_inkling.engine.decode",
  "Engine": "tiny_inkling.engine.engine",
  "RequestStatus": "tiny_inkling.engine.engine",
  "ChunkState": "tiny_inkling.engine.prefill",
  "PrefillRunner": "tiny_inkling.engine.prefill",
}

def __getattr__(name: str):
  if name in _LAZY:
    import importlib
    return getattr(importlib.import_module(_LAZY[name]), name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
  "BlockAllocator", "ChunkState", "DecodeRunner",
  "Engine", "KVArena", "KVManager", "MatchResult", "PrefillRunner", "RadixTree",
  "RequestState", "RequestStatus", "Snapshot", "SnapshotStore",
  "plan", "plan_cut",
]
