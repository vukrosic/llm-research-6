#!/usr/bin/env python3
"""
Quick test script for ablation studies system.
This script verifies that the ablation framework is working correctly.
"""

import os
import sys
import tempfile
import shutil
from ablation_studies import create_ablation_experiments, AblationConfig, ModelConfig

def test_experiment_creation():
    """Test that experiments are created correctly"""
    print("🧪 Testing experiment creation...")

    experiments = create_ablation_experiments()
    print(f"✅ Created {len(experiments)} experiments")

    # Check that all experiments have required attributes
    required_attrs = ['name', 'description', 'base_config']
    for exp in experiments:
        for attr in required_attrs:
            assert hasattr(exp, attr), f"Experiment missing {attr}"

    print("✅ All experiments have required attributes")

    # Test baseline experiment
    baseline = AblationConfig(
        name="test_baseline",
        description="Test baseline",
        base_config=ModelConfig()
    )

    config = baseline.get_modified_config()
    assert config.d_model == 384, "Baseline config not applied correctly"

    print("✅ Baseline experiment creation works")

def test_config_modification():
    """Test that configuration modifications work"""
    print("\n🧪 Testing configuration modifications...")

    base_config = ModelConfig()

    # Test model size modification
    exp = AblationConfig(
        name="test_size",
        description="Test size modification",
        base_config=base_config,
        d_model=512,
        n_layers=8
    )

    modified_config = exp.get_modified_config()
    assert modified_config.d_model == 512, "d_model not modified correctly"
    assert modified_config.n_layers == 8, "n_layers not modified correctly"
    assert modified_config.d_k == 512 // 8, "d_k not calculated correctly"

    print("✅ Configuration modifications work correctly")

def test_file_structure():
    """Test that the file structure is correct"""
    print("\n🧪 Testing file structure...")

    required_files = [
        'ablation_studies.py',
        'run_ablations.py',
        'README_ABLATIONS.md',
        'llm.py'
    ]

    for file in required_files:
        assert os.path.exists(file), f"Required file {file} not found"

    print("✅ All required files present")

def test_import_structure():
    """Test that all imports work correctly"""
    print("\n🧪 Testing imports...")

    try:
        from ablation_studies import (
            AblationConfig, ModelConfig, create_ablation_experiments,
            run_ablation_experiment, analyze_ablation_results
        )
        print("✅ Ablation study imports work")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

    try:
        from llm import MinimalLLM, train_model
        print("✅ Main LLM imports work")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

    return True

def test_runner_script():
    """Test that the runner script works"""
    print("\n🧪 Testing runner script...")

    # Test listing experiments
    import subprocess
    result = subprocess.run([
        sys.executable, 'run_ablations.py', '--list'
    ], capture_output=True, text=True, cwd=os.getcwd())

    if result.returncode == 0:
        assert 'baseline' in result.stdout, "Baseline experiment not listed"
        print("✅ Runner script --list works")
    else:
        print(f"❌ Runner script failed: {result.stderr}")
        return False

    return True

def main():
    """Run all tests"""
    print("🚀 Starting ablation system tests...\n")

    tests = [
        test_import_structure,
        test_experiment_creation,
        test_config_modification,
        test_file_structure,
        test_runner_script
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with error: {e}")

    print(f"\n🎉 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("✅ All tests passed! Ablation system is ready to use.")
        print("\n📝 Next steps:")
        print("   1. Run 'python run_ablations.py --list' to see all experiments")
        print("   2. Run 'python run_ablations.py --experiment baseline' to test baseline")
        print("   3. Run 'python run_ablations.py --max 3' to run first 3 experiments")
    else:
        print("❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()
