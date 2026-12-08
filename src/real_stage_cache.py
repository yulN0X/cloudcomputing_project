"""Bounded LRU stage-artifact cache supporting RAM and fast local disk tiers."""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import shutil
import time
from collections import OrderedDict
from typing import Any, Dict, Tuple


def _try_import_torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError:
        return None


class BoundedStageCache:
    """Real LRU stage cache enforcing a strict byte capacity across training restarts.

    Stores intermediate outputs keyed by (stage_name, sample_key) either in RAM
    (tier='memory') or under a fast local scratch directory (tier='disk').
    Evicts least-recently-used entries whenever inserting an item would exceed
    budget_mb.
    """

    def __init__(
        self,
        budget_mb: float,
        tier: str = "disk",
        cache_dir: str = "/tmp/tcc_stage_cache",
    ) -> None:
        if tier not in {"memory", "disk"}:
            raise ValueError(f"Unsupported cache tier: {tier}")
        self.budget_bytes = max(0, int(budget_mb * 1024 * 1024))
        self.tier = tier
        self.cache_dir = cache_dir
        self._entries: "OrderedDict[Tuple[str, str], Tuple[Any, int]]" = OrderedDict()
        self._used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._per_stage_bytes: Dict[str, int] = {}
        self._torch = _try_import_torch()

        if self.tier == "disk":
            os.makedirs(self.cache_dir, exist_ok=True)

    def _serialize(self, obj: Any) -> bytes:
        buf = io.BytesIO()
        if self._torch is not None:
            self._torch.save(obj, buf)
        else:
            pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
        return buf.getvalue()

    def _deserialize(self, raw: bytes) -> Any:
        buf = io.BytesIO(raw)
        if self._torch is not None:
            return self._torch.load(buf, map_location="cpu", weights_only=False)
        return pickle.load(buf)

    def _disk_path(self, stage_name: str, sample_key: str) -> str:
        digest = hashlib.sha1(f"{stage_name}::{sample_key}".encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{digest}.bin")

    def _evict_lru(self) -> None:
        key, (payload, size_bytes) = self._entries.popitem(last=False)
        stage_name, _ = key
        self._used_bytes = max(0, self._used_bytes - size_bytes)
        self._per_stage_bytes[stage_name] = max(
            0, self._per_stage_bytes.get(stage_name, 0) - size_bytes
        )
        self.evictions += 1
        if self.tier == "disk" and isinstance(payload, str) and os.path.exists(payload):
            try:
                os.remove(payload)
            except OSError:
                pass

    def put(self, stage_name: str, sample_key: str, obj: Any) -> Tuple[float, int]:
        """Serialize and insert a stage output, evicting LRU items if over budget."""
        t0 = time.perf_counter()
        if self.budget_bytes <= 0:
            return 0.0, 0

        raw = self._serialize(obj)
        size_bytes = len(raw)
        if size_bytes > self.budget_bytes:
            return (time.perf_counter() - t0) * 1000.0, 0

        full_key = (stage_name, str(sample_key))
        if full_key in self._entries:
            old_payload, old_size = self._entries.pop(full_key)
            self._used_bytes = max(0, self._used_bytes - old_size)
            self._per_stage_bytes[stage_name] = max(
                0, self._per_stage_bytes.get(stage_name, 0) - old_size
            )
            if self.tier == "disk" and isinstance(old_payload, str) and os.path.exists(old_payload):
                try:
                    os.remove(old_payload)
                except OSError:
                    pass

        while self._used_bytes + size_bytes > self.budget_bytes and self._entries:
            self._evict_lru()

        if self.tier == "disk":
            os.makedirs(self.cache_dir, exist_ok=True)
            fpath = self._disk_path(stage_name, str(sample_key))
            with open(fpath, "wb") as f:
                f.write(raw)
            payload: Any = fpath
        else:
            payload = raw

        self._entries[full_key] = (payload, size_bytes)
        self._used_bytes += size_bytes
        self._per_stage_bytes[stage_name] = (
            self._per_stage_bytes.get(stage_name, 0) + size_bytes
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, size_bytes

    def get(self, stage_name: str, sample_key: str) -> Tuple[bool, Any, float]:
        """Retrieve a cached stage output if present, updating LRU recency."""
        t0 = time.perf_counter()
        full_key = (stage_name, str(sample_key))
        entry = self._entries.get(full_key)
        if entry is None:
            self.misses += 1
            return False, None, (time.perf_counter() - t0) * 1000.0

        payload, size_bytes = entry
        if self.tier == "disk":
            if not isinstance(payload, str) or not os.path.exists(payload):
                self._entries.pop(full_key, None)
                self._used_bytes = max(0, self._used_bytes - size_bytes)
                self.misses += 1
                return False, None, (time.perf_counter() - t0) * 1000.0
            with open(payload, "rb") as f:
                raw = f.read()
        else:
            raw = payload

        obj = self._deserialize(raw)
        self._entries.move_to_end(full_key, last=True)
        self.hits += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return True, obj, elapsed_ms

    def clear(self) -> None:
        """Remove all cached entries and reclaim disk scratch directory."""
        self._entries.clear()
        self._used_bytes = 0
        self._per_stage_bytes.clear()
        if self.tier == "disk" and os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            os.makedirs(self.cache_dir, exist_ok=True)

    def stats(self) -> Dict[str, Any]:
        """Return cache utilization and hit/miss/eviction counters."""
        return {
            "tier": self.tier,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "entries": len(self._entries),
            "used_mb": round(self._used_bytes / (1024 * 1024), 2),
            "budget_mb": round(self.budget_bytes / (1024 * 1024), 2),
            "per_stage_mb": {
                k: round(v / (1024 * 1024), 2)
                for k, v in sorted(self._per_stage_bytes.items())
            },
        }
