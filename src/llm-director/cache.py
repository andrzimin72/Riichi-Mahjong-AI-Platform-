"""
cache.py

Semantic caching for LLM responses.

Key insight: Similar game states should get similar advice. We cache responses
by state hash, with fuzzy matching for near-duplicate states.

This is CRITICAL for performance — without caching, the LLM would be called
thousands of times per game, at ~100-500ms each.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cache entry."""
    state_hash: str
    state_signature: Dict[str, Any]  # Key features for similarity matching
    response: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    hit_count: int = 0


class SemanticCache:
    """
    LRU cache with semantic similarity matching.

    Two states are considered "similar" if their key strategic features match:
        - Shanten number
        - Riichi status of all players
        - Honba/kyotaku
        - Wall remaining (binned)
        - Whether in response phase
        - Set of safe tiles (Jaccard similarity)

    If a new state is similar enough to a cached state, return the cached response.
    """

    def __init__(
        self,
        max_size: int = 10000,
        similarity_threshold: float = 0.85,
        ttl_seconds: Optional[float] = None,
    ):
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds

        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _compute_signature(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract key strategic features from a state for similarity matching.

        This is what determines if two states are "similar enough" to share a response.
        """
        return {
            "shanten": state_dict.get("shanten", -1),
            "riichi_players": tuple(state_dict.get("riichi_players", [])),
            "honba": state_dict.get("honba", 0),
            "kyotaku": state_dict.get("kyotaku", 0),
            "wall_bin": state_dict.get("wall_remaining", 70) // 10,  # Bin by 10
            "is_response": state_dict.get("is_response_phase", False),
            "agent_seat": state_dict.get("agent_seat", 0),
            "bakaze": state_dict.get("bakaze", 27),
            "hand_size": len(state_dict.get("hand", [])),
            "safe_tiles": tuple(sorted(state_dict.get("safe_tiles", []))),
            "dangerous_tiles": tuple(sorted(state_dict.get("dangerous_tiles", []))),
        }

    def _compute_hash(self, signature: Dict[str, Any]) -> str:
        """Compute a hash of the signature for exact-match lookup."""
        serialized = json.dumps(signature, sort_keys=True)
        return hashlib.sha256(serialized.encode()).hexdigest()[:16]

    def _jaccard_similarity(self, a: Tuple, b: Tuple) -> float:
        """Compute Jaccard similarity between two tuples."""
        if not a and not b:
            return 1.0
        set_a = set(a)
        set_b = set(b)
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0

    def _compute_similarity(
        self, sig1: Dict[str, Any], sig2: Dict[str, Any]
    ) -> float:
        """
        Compute overall similarity between two state signatures.

        Returns a value in [0, 1]. Higher = more similar.
        """
        # Exact-match features
        exact_features = [
            "shanten", "riichi_players", "honba", "kyotaku",
            "wall_bin", "is_response", "agent_seat", "bakaze",
        ]
        exact_matches = sum(1 for f in exact_features if sig1.get(f) == sig2.get(f))
        exact_score = exact_matches / len(exact_features)

        # Jaccard similarity for set features
        safe_sim = self._jaccard_similarity(
            sig1.get("safe_tiles", ()), sig2.get("safe_tiles", ())
        )
        danger_sim = self._jaccard_similarity(
            sig1.get("dangerous_tiles", ()), sig2.get("dangerous_tiles", ())
        )

        # Weighted combination
        return 0.7 * exact_score + 0.15 * safe_sim + 0.15 * danger_sim

    def get(self, state_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Look up a cached response for the given state.

        Returns the cached response if found (exact or similar match), else None.
        """
        signature = self._compute_signature(state_dict)
        state_hash = self._compute_hash(signature)

        # Exact match first
        if state_hash in self._cache:
            entry = self._cache[state_hash]
            if self._is_valid(entry):
                entry.hit_count += 1
                self._hits += 1
                self._cache.move_to_end(state_hash)  # LRU update
                logger.debug("Cache EXACT hit: %s", state_hash)
                return entry.response
            else:
                del self._cache[state_hash]

        # Semantic similarity search
        best_match = None
        best_similarity = 0.0
        for h, entry in self._cache.items():
            if not self._is_valid(entry):
                continue
            similarity = self._compute_similarity(signature, entry.state_signature)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (h, entry)

        if best_match is not None and best_similarity >= self.similarity_threshold:
            h, entry = best_match
            entry.hit_count += 1
            self._hits += 1
            self._cache.move_to_end(h)
            logger.debug(
                "Cache SIMILAR hit: %s (similarity=%.3f)", h, best_similarity
            )
            return entry.response

        self._misses += 1
        return None

    def put(
        self,
        state_dict: Dict[str, Any],
        response: Dict[str, Any],
    ) -> None:
        """Add a response to the cache."""
        signature = self._compute_signature(state_dict)
        state_hash = self._compute_hash(signature)

        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size:
            self._cache.popitem(last=False)

        self._cache[state_hash] = CacheEntry(
            state_hash=state_hash,
            state_signature=signature,
            response=response,
        )
        logger.debug("Cache PUT: %s", state_hash)

    def _is_valid(self, entry: CacheEntry) -> bool:
        """Check if a cache entry is still valid (not expired)."""
        if self.ttl_seconds is None:
            return True
        return (time.time() - entry.timestamp) < self.ttl_seconds

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "avg_hits_per_entry": (
                sum(e.hit_count for e in self._cache.values()) / len(self._cache)
                if self._cache else 0.0
            ),
        }

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing SemanticCache...")
    print("=" * 70)

    cache = SemanticCache(max_size=100, similarity_threshold=0.85)

    # Test 1: Exact match
    print("\n[1/3] Exact match")
    state1 = {
        "shanten": 2,
        "riichi_players": [False, True, False, False],
        "honba": 0,
        "kyotaku": 1,
        "wall_remaining": 45,
        "is_response_phase": False,
        "agent_seat": 0,
        "bakaze": 27,
        "hand": [0, 1, 2, 3, 4],
        "safe_tiles": [4, 13],
        "dangerous_tiles": [5, 14],
    }
    cache.put(state1, {"advice": "play aggressively"})

    result = cache.get(state1)
    assert result is not None
    assert result["advice"] == "play aggressively"
    print(f"  ✅ Exact match works. Cache stats: {cache.stats()}")

    # Test 2: Similar match
    print("\n[2/3] Similar match")
    state2 = dict(state1)
    state2["hand"] = [0, 1, 2, 3, 5]  # Slightly different hand
    state2["safe_tiles"] = [4, 13, 22]  # One more safe tile

    result = cache.get(state2)
    assert result is not None  # Should match state1 via similarity
    print(f"  ✅ Similar match works. Cache stats: {cache.stats()}")

    # Test 3: Dissimilar state
    print("\n[3/3] Dissimilar state")
    state3 = {
        "shanten": 0,  # Different shanten
        "riichi_players": [True, True, True, False],  # Very different
        "honba": 5,
        "kyotaku": 3,
        "wall_remaining": 5,
        "is_response_phase": True,
        "agent_seat": 2,
        "bakaze": 28,
        "hand": [10, 11, 12, 13, 14, 15],
        "safe_tiles": [],
        "dangerous_tiles": [0, 1, 2, 3, 4, 5],
    }
    result = cache.get(state3)
    assert result is None  # Should NOT match
    print(f"  ✅ Dissimilar state correctly missed. Cache stats: {cache.stats()}")

    print("\n" + "=" * 70)
    print("✅ All cache tests passed!")
    print("=" * 70)