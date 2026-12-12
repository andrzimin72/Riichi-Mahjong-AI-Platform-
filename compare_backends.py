"""
compare_backends.py

Compare performance of all shanten calculator backends.

Usage:
    python compare_backends.py
"""

import time
import sys


def benchmark_backend(name, calculator_class, test_hands, iterations=10000):
    """Benchmark a single backend."""
    try:
        calc = calculator_class()
    except Exception as e:
        print(f"  ⚠️  {name}: Failed to initialize — {e}")
        return None
    
    # Warm up
    for hand in test_hands:
        calc.calculate(hand)
    
    # Benchmark
    start = time.time()
    for _ in range(iterations):
        for hand in test_hands:
            calc.calculate(hand)
    elapsed = time.time() - start
    
    total_calcs = iterations * len(test_hands)
    calcs_per_sec = total_calcs / elapsed
    
    return calcs_per_sec


def main():
    print("\n" + "=" * 60)
    print("  ⚡ Shanten Calculator Backend Comparison")
    print("=" * 60)
    
    test_hands = [
        [0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31],
        [0, 2, 3, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31],
        [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31],
        [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33],
        [0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31, 31, 33],
    ]
    
    iterations = 10000
    print(f"\n  Running {iterations * len(test_hands):,} calculations per backend...\n")
    
    results = {}
    
    # Test pure Python
    print("  Testing pure Python backend...")
    try:
        from src.env.shanten_pure import ShantenCalculator as PureCalc
        speed = benchmark_backend("Pure Python", PureCalc, test_hands, iterations)
        if speed:
            results["Pure Python"] = speed
            print(f"     {speed:,.0f} calcs/sec")
    except ImportError:
        print("     ⚠️  Not available")
    
    # Test optimized Python
    print("  Testing optimized Python backend...")
    try:
        from src.env.shanten_optimized import ShantenCalculator as OptCalc
        speed = benchmark_backend("Optimized Python", OptCalc, test_hands, iterations)
        if speed:
            results["Optimized Python"] = speed
            print(f"     {speed:,.0f} calcs/sec")
    except ImportError:
        print("     ⚠️  Not available")
    
    # Test Cython
    print("  Testing Cython backend...")
    try:
        from src.env.shanten import ShantenCalculator as UnifiedCalc
        calc = UnifiedCalc()
        if calc.backend == "cython":
            speed = benchmark_backend("Cython", UnifiedCalc, test_hands, iterations)
            if speed:
                results["Cython"] = speed
                print(f"     {speed:,.0f} calcs/sec")
        else:
            print(f"     ⚠️  Cython not active (using {calc.backend})")
    except ImportError:
        print("     ⚠️  Not available")
    
    # Summary
    print("\n" + "=" * 60)
    print("  📊 Performance Summary")
    print("=" * 60)
    
    if results:
        baseline = results.get("Pure Python", min(results.values()))
        
        print(f"\n  {'Backend':<25s} {'Speed':>15s} {'Speedup':>10s}")
        print(f"  {'-'*25} {'-'*15} {'-'*10}")
        
        for name, speed in sorted(results.items(), key=lambda x: x[1], reverse=True):
            speedup = speed / baseline
            print(f"  {name:<25s} {speed:>12,.0f}/s {speedup:>8.1f}x")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()