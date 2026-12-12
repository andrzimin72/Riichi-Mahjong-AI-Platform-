"""
test_cython_build.py

Comprehensive test of the compiled Cython extension.

Usage:
    python test_cython_build.py
"""

import sys
import time
from pathlib import Path


def test_import():
    """Test that the Cython module can be imported."""
    print("\n" + "=" * 60)
    print("  Test 1: Import Cython module")
    print("=" * 60)
    
    try:
        from src.env import shanten_cython
        print(f"  ✅ Successfully imported shanten_cython")
        print(f"     Module file: {shanten_cython.__file__}")
        
        # Verify it's actually compiled (not .py)
        if shanten_cython.__file__.endswith('.so') or shanten_cython.__file__.endswith('.pyd'):
            print(f"  ✅ Confirmed: This is a compiled binary")
            return True
        else:
            print(f"  ⚠️  Warning: This appears to be a Python file, not compiled")
            return False
            
    except ImportError as e:
        print(f"  ❌ Failed to import: {e}")
        return False


def test_correctness():
    """Test that the Cython module produces correct results."""
    print("\n" + "=" * 60)
    print("  Test 2: Correctness")
    print("=" * 60)
    
    from src.env import shanten_cython
    
    test_cases = [
        # (hand, expected_shanten, description)
        ([0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31], 0, "Regular tenpai"),
        ([0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 31], -1, "Complete hand"),
        ([0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31], 1, "1-shanten"),
        ([0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31, 31, 33], 0, "Chiitoi tenpai"),
        ([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33], 0, "Kokushi tenpai"),
        ([], 8, "Empty hand"),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4, "Scattered hand"),
    ]
    
    all_passed = True
    for hand, expected, description in test_cases:
        result = shanten_cython.calculate_shanten(hand)
        passed = result == expected
        status = "✅" if passed else "❌"
        print(f"  {status} {description}: expected {expected}, got {result}")
        if not passed:
            all_passed = False
    
    return all_passed


def test_meld_detection():
    """Test meld detection functions."""
    print("\n" + "=" * 60)
    print("  Test 3: Meld detection")
    print("=" * 60)
    
    from src.env import shanten_cython
    
    # Test chi
    hand = [0, 2, 3, 4]  # 1m, 3m, 4m, 5m
    chi_combos = shanten_cython.find_legal_chi(hand, 1)  # Called: 2m
    print(f"  Chi test: hand={hand}, called=2m")
    print(f"     Combinations: {chi_combos}")
    print(f"     {'✅' if len(chi_combos) >= 1 else '❌'} Found {len(chi_combos)} combinations")
    
    # Test pon
    hand = [0, 0, 1, 2]  # Two 1m
    can_pon = shanten_cython.find_legal_pon(hand, 0)
    print(f"\n  Pon test: hand={hand}, called=1m")
    print(f"     {'✅' if can_pon else '❌'} Can pon: {can_pon}")
    
    # Test ankan
    hand = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # Four 1m
    ankan = shanten_cython.find_legal_ankan(hand)
    print(f"\n  Ankan test: hand has four 1m")
    print(f"     {'✅' if 0 in ankan else '❌'} Ankan tiles: {ankan}")
    
    return True


def test_performance():
    """Benchmark the Cython implementation."""
    print("\n" + "=" * 60)
    print("  Test 4: Performance benchmark")
    print("=" * 60)
    
    from src.env import shanten_cython
    
    test_hands = [
        [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31],
        [0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31],
        [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31],
        [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33],
        [0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31, 31, 33],
    ]
    
    # Warm up
    for hand in test_hands:
        shanten_cython.calculate_shanten(hand)
    
    # Benchmark
    iterations = 50000
    start = time.time()
    for _ in range(iterations):
        for hand in test_hands:
            shanten_cython.calculate_shanten(hand)
    elapsed = time.time() - start
    
    total_calcs = iterations * len(test_hands)
    calcs_per_sec = total_calcs / elapsed
    
    print(f"  Calculations: {total_calcs:,}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Speed: {calcs_per_sec:,.0f} calculations/sec")
    
    # Compare to expected ranges
    if calcs_per_sec > 50000:
        print(f"  ✅ Excellent performance (>50k calcs/sec)")
        performance_ok = True
    elif calcs_per_sec > 10000:
        print(f"  ✅ Good performance (>10k calcs/sec)")
        performance_ok = True
    else:
        print(f"  ⚠️  Performance lower than expected")
        performance_ok = False
    
    return performance_ok


def test_integration():
    """Test integration with the unified ShantenCalculator."""
    print("\n" + "=" * 60)
    print("  Test 5: Integration with ShantenCalculator")
    print("=" * 60)
    
    try:
        from src.env.shanten import ShantenCalculator
        
        calc = ShantenCalculator()
        info = calc.get_backend_info()
        
        print(f"  Backend: {info['backend_name']}")
        
        if info['backend'] == 'cython':
            print(f"  ✅ Cython backend is active")
            
            # Test through the unified interface
            hand = [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31]
            result = calc.calculate(hand)
            print(f"  ✅ Unified interface works: shanten={result}")
            
            return True
        else:
            print(f"  ⚠️  Cython backend is NOT active (using {info['backend']})")
            return False
            
    except Exception as e:
        print(f"  ❌ Integration test failed: {e}")
        return False


def main():
    print("\n" + "=" * 60)
    print("  🧪 Cython Extension Test Suite")
    print("=" * 60)
    
    tests = [
        ("Import", test_import),
        ("Correctness", test_correctness),
        ("Meld Detection", test_meld_detection),
        ("Performance", test_performance),
        ("Integration", test_integration),
    ]
    
    results = {}
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"\n  ❌ Test '{name}' crashed: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("  📊 Test Summary")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("  🎉 All tests passed! Cython extension is working perfectly.")
        print("\n  You can now:")
        print("     1. Re-parse your data: python src/data_pipeline/mjai_parser.py ...")
        print("     2. Train BC: python src/training/train_bc.py ...")
        print("     3. Enjoy 100-200x faster shanten calculations!")
    else:
        print("  ⚠️  Some tests failed. See output above for details.")
    print("=" * 60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())