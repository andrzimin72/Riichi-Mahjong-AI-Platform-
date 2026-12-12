"""
shanten.py

Auto-selecting shanten calculator.

Priority order:
    1. Cython implementation (fastest, 100-200x speedup)
    2. Optimized Python with memoization (fast, 20-30x speedup)
    3. Pure Python baseline (slowest, reference implementation)

Usage:
    from src.env.shanten import ShantenCalculator
    
    calc = ShantenCalculator()
    shanten = calc.calculate(hand)

The calculator automatically uses the fastest available backend.
"""

from __future__ import annotations

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


# ==========================================
# Try to import the fastest available backend
# ==========================================
_BACKEND = None
_BACKEND_NAME = None

try:
    # Try Cython first (fastest)
    from . import shanten_cython as _cython_backend
    _BACKEND = "cython"
    _BACKEND_NAME = "Cython (100-200x faster)"
    logger.info(f"✅ Using Cython shanten backend")
except ImportError:
    try:
        # Try optimized Python next
        from . import shanten_optimized as _optimized_backend
        _BACKEND = "optimized"
        _BACKEND_NAME = "Optimized Python (20-30x faster)"
        logger.info(f"✅ Using optimized Python shanten backend")
    except ImportError:
        # Fall back to pure Python
        _BACKEND = "pure"
        _BACKEND_NAME = "Pure Python (baseline)"
        logger.warning(f"⚠️  Using pure Python shanten backend (slow)")


# ==========================================
# Unified ShantenCalculator class
# ==========================================
class ShantenCalculator:
    """
    Unified shanten calculator with automatic backend selection.
    
    Provides a consistent API regardless of which backend is available.
    """
    
    def __init__(self, use_cache: bool = True, use_tables: bool = True):
        """
        Initialize the calculator.
        
        Args:
            use_cache: Enable memoization (only used in Python backends)
            use_tables: Enable lookup tables (only used in optimized Python)
        """
        self.use_cache = use_cache
        self.use_tables = use_tables
        self.backend = _BACKEND
        self.backend_name = _BACKEND_NAME
        
        # Initialize Python backends if needed
        if _BACKEND == "optimized":
            self._calc = _optimized_backend.ShantenCalculator(
                use_cache=use_cache,
                use_tables=use_tables,
            )
        elif _BACKEND == "pure":
            # Import the pure Python version
            from . import shanten_pure as _pure_backend
            self._calc = _pure_backend.ShantenCalculator()
        else:
            self._calc = None  # Cython doesn't need a class instance
    
    def calculate(self, hand: List[int]) -> int:
        """
        Calculate shanten number for a hand.
        
        Args:
            hand: List of tile IDs (0-33)
        
        Returns:
            Shanten number (-1 = complete, 0 = tenpai, 1+ = away)
        """
        if self.backend == "cython":
            return _cython_backend.calculate_shanten(hand)
        else:
            return self._calc.calculate(hand)
    
    def calculate_ukeire(
        self,
        hand: List[int],
        visible_tiles: Optional[List[int]] = None,
    ):
        """Calculate ukeire (acceptance count)."""
        if self.backend == "cython":
            # Cython version doesn't have ukeire built-in yet
            # Use a simple implementation
            return self._calculate_ukeire_simple(hand, visible_tiles)
        else:
            return self._calc.calculate_ukeire(hand, visible_tiles)
    
    def _calculate_ukeire_simple(self, hand, visible_tiles):
        """Simple ukeire calculation for Cython backend."""
        from dataclasses import dataclass
        
        @dataclass
        class UkeireResult:
            ukeire_count: int
            ukeire_tiles: list
            remaining_counts: list
        
        if not hand:
            return UkeireResult(0, [], [0] * 34)
        
        # Build visible counts
        visible_counts = [0] * 34
        if visible_tiles:
            for tile in visible_tiles:
                if 0 <= tile < 34:
                    visible_counts[tile] += 1
        
        hand_counts = [0] * 34
        for tile in hand:
            if 0 <= tile < 34:
                hand_counts[tile] += 1
            visible_counts[tile] += 1
        
        current_shanten = self.calculate(hand)
        
        ukeire_tiles = []
        ukeire_count = 0
        remaining_counts = [0] * 34
        
        for tile_id in range(34):
            remaining = 4 - visible_counts[tile_id]
            if remaining <= 0 or hand_counts[tile_id] >= 4:
                continue
            
            new_hand = hand + [tile_id]
            new_shanten = self.calculate(new_hand)
            
            if new_shanten < current_shanten:
                ukeire_tiles.append(tile_id)
                ukeire_count += remaining
                remaining_counts[tile_id] = remaining
        
        return UkeireResult(ukeire_count, ukeire_tiles, remaining_counts)
    
    def find_legal_chi(self, hand: List[int], called_tile: int) -> List[List[int]]:
        """Find all legal chi combinations."""
        if self.backend == "cython":
            return _cython_backend.find_legal_chi(hand, called_tile)
        else:
            return self._calc.find_legal_chi(hand, called_tile)
    
    def find_legal_pon(self, hand: List[int], called_tile: int) -> bool:
        """Check if pon is legal."""
        if self.backend == "cython":
            return _cython_backend.find_legal_pon(hand, called_tile)
        else:
            return self._calc.find_legal_pon(hand, called_tile)
    
    def find_legal_daiminkan(self, hand: List[int], called_tile: int) -> bool:
        """Check if open kan is legal."""
        if self.backend == "cython":
            return _cython_backend.find_legal_daiminkan(hand, called_tile)
        else:
            return self._calc.find_legal_daiminkan(hand, called_tile)
    
    def find_legal_ankan(self, hand: List[int]) -> List[int]:
        """Find all legal closed kan declarations."""
        if self.backend == "cython":
            return _cython_backend.find_legal_ankan(hand)
        else:
            return self._calc.find_legal_ankan(hand)
    
    def find_legal_kakan(self, hand: List[int], existing_pon_tiles: List[int]) -> List[int]:
        """Find tiles that can upgrade pon to kan."""
        if self.backend == "cython":
            return _cython_backend.find_legal_kakan(hand, existing_pon_tiles)
        else:
            return self._calc.find_legal_kakan(hand, existing_pon_tiles)
    
    def is_tenpai(self, hand: List[int]) -> bool:
        """Check if hand is in tenpai."""
        return self.calculate(hand) == 0
    
    def is_complete(self, hand: List[int]) -> bool:
        """Check if hand is complete."""
        return self.calculate(hand) == -1
    
    def find_winning_tiles(self, hand: List[int]) -> List[int]:
        """Find all winning tiles (only valid if tenpai)."""
        if self.backend == "cython":
            return _cython_backend.find_winning_tiles(hand)
        else:
            return self._calc.find_winning_tiles(hand)
    
    def get_backend_info(self) -> dict:
        """Get information about the active backend."""
        return {
            "backend": self.backend,
            "backend_name": self.backend_name,
        }


# ==========================================
# Convenience functions
# ==========================================
_default_calculator = None


def get_default_calculator() -> ShantenCalculator:
    """Get or create the default calculator instance."""
    global _default_calculator
    if _default_calculator is None:
        _default_calculator = ShantenCalculator()
        logger.info(f"🎯 Shanten backend: {_default_calculator.backend_name}")
    return _default_calculator


def calculate_shanten(hand: List[int]) -> int:
    """Convenience function: calculate shanten using default calculator."""
    return get_default_calculator().calculate(hand)


def calculate_ukeire(hand: List[int], visible: Optional[List[int]] = None) -> int:
    """Convenience function: calculate ukeire count."""
    return get_default_calculator().calculate_ukeire(hand, visible).ukeire_count


# ==========================================
# Module initialization message
# ==========================================
logger.info(f"🀄 Shanten calculator loaded: {_BACKEND_NAME}")


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    import time
    
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 60)
    print("🧪 Shanten Calculator Test")
    print("=" * 60)
    
    calc = ShantenCalculator()
    info = calc.get_backend_info()
    print(f"Backend: {info['backend_name']}")
    
    # Test cases
    test_cases = [
        ([0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31], 0, "Tenpai"),
        ([0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 31], -1, "Complete"),
        ([0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31], 1, "1-shanten"),
        ([0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31, 31, 33], 0, "Chiitoi tenpai"),
        ([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33], 0, "Kokushi tenpai"),
    ]
    
    print("\n📋 Correctness tests:")
    all_passed = True
    for hand, expected, description in test_cases:
        result = calc.calculate(hand)
        status = "✅" if result == expected else "❌"
        if result != expected:
            all_passed = False
        print(f"  {status} {description}: expected {expected}, got {result}")
    
    # Performance test
    print("\n⚡ Performance test:")
    iterations = 10000
    test_hands = [tc[0] for tc in test_cases]
    
    start = time.time()
    for _ in range(iterations):
        for hand in test_hands:
            calc.calculate(hand)
    elapsed = time.time() - start
    
    total_calcs = iterations * len(test_hands)
    print(f"  Calculations: {total_calcs:,}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Speed: {total_calcs / elapsed:,.0f} calcs/sec")
    
    # Meld detection tests
    print("\n🎯 Meld detection tests:")
    hand = [0, 0, 1, 2, 3]  # Two 1m, plus 2m, 3m, 4m
    print(f"  Pon on 1m: {calc.find_legal_pon(hand, 0)} (expected: True)")
    print(f"  Chi on 2m (ID 1): {calc.find_legal_chi(hand, 1)}")
    print(f"  Ankan: {calc.find_legal_ankan([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])}")
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed!")
    print("=" * 60)