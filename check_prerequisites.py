"""
check_prerequisites.py

Diagnostic script to verify all prerequisites for building the Cython extension.
Run this BEFORE attempting to build.

Usage:
    python check_prerequisites.py
"""

import sys
import os
import platform
import shutil
import subprocess
from pathlib import Path


def print_header(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print('=' * 60)


def print_status(label: str, ok: bool, detail: str = ""):
    status = "✅" if ok else "❌"
    extra = f" — {detail}" if detail else ""
    print(f"  {status} {label}{extra}")
    return ok


def check_python_version():
    """Check Python version (need 3.10+)."""
    print_header("Python Environment")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    ok = version.major >= 3 and version.minor >= 10
    
    print_status(f"Python version: {version_str}", ok, 
                 "OK" if ok else "Need Python 3.10+")
    print(f"     Executable: {sys.executable}")
    print(f"     Platform: {platform.platform()}")
    print(f"     Architecture: {platform.machine()}")
    
    return ok


def check_c_compiler():
    """Check for C compiler."""
    print_header("C Compiler")
    
    system = platform.system()
    
    if system == "Windows":
        # Check for MSVC
        compilers = ["cl", "gcc", "clang"]
    else:
        compilers = ["gcc", "clang", "cc"]
    
    found_compiler = None
    for compiler in compilers:
        path = shutil.which(compiler)
        if path:
            found_compiler = (compiler, path)
            break
    
    if found_compiler:
        name, path = found_compiler
        print_status(f"C compiler found: {name}", True, path)
        
        # Try to get version
        try:
            result = subprocess.run(
                [name, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            version_line = result.stdout.split('\n')[0] if result.stdout else "unknown"
            print(f"     Version: {version_line}")
        except Exception:
            pass
        
        return True
    else:
        print_status("C compiler found", False)
        
        if system == "Windows":
            print("\n  💡 Install Visual Studio Build Tools:")
            print("     https://visualstudio.microsoft.com/visual-cpp-build-tools/")
            print("     Select 'Desktop development with C++' workload")
        elif system == "Darwin":
            print("\n  💡 Install Xcode Command Line Tools:")
            print("     xcode-select --install")
        else:
            print("\n  💡 Install GCC:")
            print("     Ubuntu/Debian: sudo apt-get install build-essential")
            print("     Fedora: sudo dnf install gcc gcc-c++ python3-devel")
            print("     macOS: xcode-select --install")
        
        return False


def check_python_packages():
    """Check required Python packages."""
    print_header("Python Packages")
    
    required = {
        "cython": "Cython",
        "numpy": "NumPy",
        "setuptools": "setuptools",
    }
    
    all_ok = True
    for package, display_name in required.items():
        try:
            mod = __import__(package)
            version = getattr(mod, "__version__", "unknown")
            print_status(f"{display_name} installed", True, f"v{version}")
        except ImportError:
            print_status(f"{display_name} installed", False)
            all_ok = False
    
    if not all_ok:
        print("\n  💡 Install missing packages:")
        print("     pip install cython numpy setuptools")
    
    # Check optional packages
    print("\n  Optional packages:")
    optional = ["torch", "ray", "gymnasium", "tqdm"]
    for package in optional:
        try:
            mod = __import__(package)
            version = getattr(mod, "__version__", "unknown")
            print(f"     ✅ {package}: v{version}")
        except ImportError:
            print(f"     ⚠️  {package}: not installed")
    
    return all_ok


def check_project_structure():
    """Check that the project files are in place."""
    print_header("Project Structure")
    
    required_files = [
        "src/env/shanten_cython.pyx",
        "src/env/shanten.py",
        "src/env/shanten_optimized.py",
        "setup_cython.py",
    ]
    
    all_ok = True
    for file_path in required_files:
        exists = Path(file_path).exists()
        print_status(f"File exists: {file_path}", exists)
        if not exists:
            all_ok = False
    
    return all_ok


def check_build_environment():
    """Check Python development headers."""
    print_header("Python Development Headers")
    
    # Check for Python.h
    try:
        import sysconfig
        include_dir = sysconfig.get_path('include')
        python_h = Path(include_dir) / "Python.h"
        
        if python_h.exists():
            print_status("Python.h found", True, str(python_h))
            return True
        else:
            print_status("Python.h found", False, f"Looked in {include_dir}")
            print("\n  💡 Install Python dev headers:")
            print("     Ubuntu/Debian: sudo apt-get install python3-dev")
            print("     Fedora: sudo dnf install python3-devel")
            return False
    except Exception as e:
        print_status("Python.h check", False, str(e))
        return False


def main():
    print("\n" + "=" * 60)
    print("  🔍 Cython Build Prerequisites Check")
    print("=" * 60)
    
    results = {
        "Python version": check_python_version(),
        "C compiler": check_c_compiler(),
        "Python packages": check_python_packages(),
        "Project structure": check_project_structure(),
        "Dev headers": check_build_environment(),
    }
    
    print_header("Summary")
    
    all_ok = True
    for check, ok in results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {check}")
        if not ok:
            all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("  ✅ All prerequisites met! Ready to build.")
        print("\n  Next step:")
        print("     python setup_cython.py build_ext --inplace")
    else:
        print("  ❌ Some prerequisites are missing.")
        print("     Please fix the issues above before building.")
    print("=" * 60 + "\n")
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())