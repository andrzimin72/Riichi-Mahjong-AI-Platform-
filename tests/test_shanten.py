"""
tests/test_shanten.py

Tests for the shanten calculator.
"""

from __future__ import annotations

import pytest

from src.env.shanten import (
    ShantenCalculator,
    calculate_shanten,
    calculate_ukeire,
)


class TestShantenCalculator:
    """Tests for shanten calculation."""
    
    @pytest.fixture
    def calc(self):
        return ShantenCalculator()
    
    def test_complete_hand(self, calc):
        """Complete hand should return shanten = -1."""
        # 1-2-3m, 4-5-6p, 7-8-9s, EEE, PP
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 31]
        assert calc.calculate(hand) == -1
    
    def test_tenpai_hand(self, calc):
        """Tenpai hand should return shanten = 0."""
        # Same hand minus one P
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        assert calc.calculate(hand) == 0
    
    def test_one_shanten(self, calc):
        """1-shanten hand should return shanten = 1."""
        # 1-3m (gap), rest complete
        hand = [0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        assert calc.calculate(hand) == 1
    
    def test_chiitoi_tenpai(self, calc):
        """Chiitoi tenpai should return shanten = 0."""
        # 6 pairs + 1 single
        hand = [0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31, 31, 33]
        assert calc.calculate(hand) == 0
    
    def test_kokushi_tenpai(self, calc):
        """Kokushi tenpai should return shanten = 0."""
        # All 13 orphans
        hand = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        assert calc.calculate(hand) == 0
    
    def test_empty_hand(self, calc):
        """Empty hand should return worst shanten."""
        assert calc.calculate([]) == 8
    
    def test_finding_winning_tiles(self, calc):
        """Should find correct winning tiles for tenpai hand."""
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        waits = calc.find_winning_tiles(hand)
        assert 31 in waits  # Should wait for P (white dragon)
    
    def test_is_tenpai(self, calc):
        """is_tenpai should correctly identify tenpai hands."""
        tenpai = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        not_tenpai = [0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        
        assert calc.is_tenpai(tenpai) is True
        assert calc.is_tenpai(not_tenpai) is False


class TestUkeire:
    """Tests for ukeire calculation."""
    
    @pytest.fixture
    def calc(self):
        return ShantenCalculator()
    
    def test_tenpai_ukeire(self, calc):
        """Tenpai hand should have ukeire equal to winning tiles."""
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        result = calc.calculate_ukeire(hand)
        
        assert result.ukeire_count > 0
        assert 31 in result.ukeire_tiles  # P should be ukeire
    
    def test_empty_hand_ukeire(self, calc):
        """Empty hand should have zero ukeire."""
        result = calc.calculate_ukeire([])
        assert result.ukeire_count == 0


class TestMeldDetection:
    """Tests for legal meld detection."""
    
    @pytest.fixture
    def calc(self):
        return ShantenCalculator()
    
    def test_legal_chi(self, calc):
        """Should detect legal chi combinations."""
        hand = [0, 2, 3, 4]  # 1m, 3m, 4m, 5m
        # Called: 2m (ID 1)
        combos = calc.find_legal_chi(hand, 1)
        assert len(combos) >= 1
        # Should find 1m-3m for 1-2-3 sequence
    
    def test_chi_on_honor(self, calc):
        """Chi should not be possible on honor tiles."""
        hand = [27, 27, 28]
        combos = calc.find_legal_chi(hand, 27)
        assert len(combos) == 0
    
    def test_legal_pon(self, calc):
        """Should detect legal pon."""
        hand = [0, 0, 1, 2]  # Two 1m
        assert calc.find_legal_pon(hand, 0) is True
        assert calc.find_legal_pon(hand, 1) is False
    
    def test_legal_daiminkan(self, calc):
        """Should detect legal open kan."""
        hand = [0, 0, 0, 1, 2]  # Three 1m
        assert calc.find_legal_daiminkan(hand, 0) is True
        assert calc.find_legal_daiminkan(hand, 1) is False
    
    def test_legal_ankan(self, calc):
        """Should detect legal closed kan."""
        hand = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # Four 1m
        ankan = calc.find_legal_ankan(hand)
        assert 0 in ankan
    
    def test_no_ankan_without_four(self, calc):
        """Should not detect kan without 4 copies."""
        hand = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # Three 1m
        ankan = calc.find_legal_ankan(hand)
        assert 0 not in ankan


class TestConvenienceFunctions:
    """Tests for convenience functions."""
    
    def test_calculate_shanten(self):
        """Convenience function should work."""
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        assert calculate_shanten(hand) == 0
    
    def test_calculate_ukeire(self):
        """Convenience function should work."""
        hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
        assert calculate_ukeire(hand) > 0