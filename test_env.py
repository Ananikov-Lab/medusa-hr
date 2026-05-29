"""Test script to verify environment setup and package installations."""

import sys
from typing import List, Tuple


def test_imports() -> List[Tuple[str, bool, str]]:
    """Test all critical imports and return results.
    
    Returns:
        List of tuples containing (module_name, success_status, error_message)
    """
    test_results = []
    
    # Test core ML/scientific packages
    ml_packages = [
        ("torch", "import torch"),
        ("pytorch_lightning", "import pytorch_lightning as pl"),
        ("numpy", "import numpy as np"),
        ("pandas", "import pandas as pd"),
        ("sklearn", "import sklearn"),
        ("scipy", "import scipy"),
        ("matplotlib", "import matplotlib.pyplot as plt"),
    ]
    
    # Test project-specific modules
    project_modules = [
        ("mass_automation", "import mass_automation"),
        ("mass_automation.formula", "from mass_automation.formula import Formula"),
        ("research.new_element_onboarding.utils", "from research.new_element_onboarding.utils import *"),
        ("research.new_element_onboarding.finetune", "from research.new_element_onboarding.finetune import *"),
        ("research.dataset_generation.dataset_generator", "from research.dataset_generation.dataset_generator import *"),
    ]
    
    all_tests = ml_packages + project_modules
    
    for module_name, import_statement in all_tests:
        try:
            exec(import_statement)
            test_results.append((module_name, True, ""))
        except ImportError as e:
            test_results.append((module_name, False, str(e)))
        except Exception as e:
            test_results.append((module_name, False, f"Unexpected error: {str(e)}"))
    
    return test_results


def main() -> None:
    """Run all environment tests and print results."""
    print("=" * 60)
    print("MEDUSA ENVIRONMENT TEST")
    print("=" * 60)
    
    print(f"\nPython version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    
    # Test imports
    print("\n" + "=" * 40)
    print("IMPORT TESTS")
    print("=" * 40)
    
    import_results = test_imports()
    passed = sum(1 for _, success, _ in import_results if success)
    total = len(import_results)
    
    for module_name, success, error_msg in import_results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status:8} {module_name}")
        if not success:
            print(f"         Error: {error_msg}")
    
    print(f"\nImport Tests: {passed}/{total} passed")
    

if __name__ == "__main__":
    main()