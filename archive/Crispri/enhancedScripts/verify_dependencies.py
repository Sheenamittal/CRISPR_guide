#!/usr/bin/env python3
"""
Verify all dependencies for CRISPRi prediction scripts
"""

import sys

def check_package(package_name, import_name=None, min_version=None):
    """Check if a package is installed and optionally verify version"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        
        status = "✓"
        note = ""
        
        if min_version and version != 'unknown':
            from packaging import version as pkg_version
            if pkg_version.parse(version) < pkg_version.parse(min_version):
                status = "⚠"
                note = f"(installed: {version}, recommended: >={min_version})"
        
        print(f"{status} {package_name:20s} {version:15s} {note}")
        return True
        
    except ImportError as e:
        print(f"✗ {package_name:20s} NOT INSTALLED")
        print(f"  Install with: pip install {package_name}")
        return False

def check_functionality():
    """Test if key functionalities work"""
    print("\n" + "="*70)
    print("FUNCTIONALITY TESTS")
    print("="*70)
    
    tests_passed = 0
    tests_total = 0
    
    # Test 1: NumPy operations
    tests_total += 1
    try:
        import numpy as np
        arr = np.array([1, 2, 3])
        assert arr.mean() == 2.0
        print("✓ NumPy operations work correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ NumPy operations failed: {e}")
    
    # Test 2: SciPy stats
    tests_total += 1
    try:
        from scipy.stats import spearmanr
        x = [1, 2, 3, 4, 5]
        y = [5, 4, 3, 2, 1]
        corr, _ = spearmanr(x, y)
        assert abs(corr + 1.0) < 0.01  # Should be -1
        print("✓ SciPy correlation calculations work correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ SciPy operations failed: {e}")
    
    # Test 3: Scikit-learn
    tests_total += 1
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=100, n_features=10, random_state=42)
        rf = RandomForestRegressor(n_estimators=10, random_state=42)
        rf.fit(X, y)
        pred = rf.predict(X[:5])
        assert len(pred) == 5
        print("✓ Scikit-learn models work correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Scikit-learn failed: {e}")
    
    # Test 4: LightGBM
    tests_total += 1
    try:
        import lightgbm as lgb
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=100, n_features=10, random_state=42)
        model = lgb.LGBMRegressor(n_estimators=10, verbose=-1)
        model.fit(X, y)
        pred = model.predict(X[:5])
        assert len(pred) == 5
        print("✓ LightGBM works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ LightGBM failed: {e}")
    
    # Test 5: Optuna
    tests_total += 1
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            x = trial.suggest_float('x', -10, 10)
            return (x - 2) ** 2
        
        study = optuna.create_study()
        study.optimize(objective, n_trials=10, show_progress_bar=False)
        assert abs(study.best_params['x'] - 2.0) < 1.0
        print("✓ Optuna optimization works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Optuna failed: {e}")
    
    # Test 6: Gensim
    tests_total += 1
    try:
        from gensim.models import Word2Vec
        sentences = [['cat', 'say', 'meow'], ['dog', 'say', 'woof']]
        model = Word2Vec(sentences, vector_size=10, min_count=1, workers=1, sg=1)
        vec = model.wv['cat']
        assert len(vec) == 10
        print("✓ Gensim Word2Vec works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Gensim failed: {e}")
    
    # Test 7: PyTorch (for GNN)
    tests_total += 1
    try:
        import torch
        x = torch.tensor([1.0, 2.0, 3.0])
        assert x.mean().item() == 2.0
        print("✓ PyTorch works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ PyTorch failed: {e}")
    
    # Test 8: PyTorch Geometric (for GNN)
    tests_total += 1
    try:
        import torch_geometric
        from torch_geometric.data import Data
        import torch
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        x = torch.tensor([[1], [2]], dtype=torch.float)
        data = Data(x=x, edge_index=edge_index.t().contiguous())
        assert data.num_nodes == 2
        print("✓ PyTorch Geometric works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"✗ PyTorch Geometric failed: {e}")
    
    print(f"\nTests passed: {tests_passed}/{tests_total}")
    return tests_passed == tests_total

def main():
    print("="*70)
    print("CRISPRI PREDICTION DEPENDENCIES CHECK")
    print("="*70)
    print(f"Python version: {sys.version}")
    print("="*70)
    
    # Core dependencies
    print("\nCORE DEPENDENCIES:")
    print("-"*70)
    packages = {
        'numpy': ('numpy', '1.24.0'),
        'scipy': ('scipy', '1.10.0'),
        'pandas': ('pandas', '1.5.0'),
        'scikit-learn': ('sklearn', '1.2.0'),
        'matplotlib': ('matplotlib', '3.5.0'),
        'seaborn': ('seaborn', '0.12.0'),
    }
    
    all_installed = True
    for pkg, (import_name, min_ver) in packages.items():
        if not check_package(pkg, import_name, min_ver):
            all_installed = False
    
    # Machine learning libraries
    print("\nMACHINE LEARNING LIBRARIES:")
    print("-"*70)
    ml_packages = {
        'lightgbm': ('lightgbm', '3.3.0'),
        'optuna': ('optuna', '3.0.0'),
        'gensim': ('gensim', '4.3.0'),
        'shap': ('shap', '0.41.0'),
        'merf': ('merf', None),
    }
    
    for pkg, (import_name, min_ver) in ml_packages.items():
        if not check_package(pkg, import_name, min_ver):
            all_installed = False
    
    # Deep learning libraries (for GNN)
    print("\nDEEP LEARNING LIBRARIES (for GNN):")
    print("-"*70)
    dl_packages = {
        'torch': ('torch', '1.13.0'),
        'torch-geometric': ('torch_geometric', None),
        'transformers': ('transformers', '4.25.0'),
    }
    
    for pkg, (import_name, min_ver) in dl_packages.items():
        if not check_package(pkg, import_name, min_ver):
            all_installed = False
    
    # Optional libraries
    print("\nOPTIONAL LIBRARIES:")
    print("-"*70)
    optional_packages = {
        'ViennaRNA': ('RNA', None),
    }
    
    for pkg, (import_name, min_ver) in optional_packages.items():
        check_package(pkg, import_name, min_ver)
    
    # Run functionality tests
    tests_passed = check_functionality()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if all_installed and tests_passed:
        print("✓ All dependencies are installed and working correctly!")
        print("✓ You can run both merf.py and gnn.py scripts.")
        return 0
    elif all_installed:
        print("⚠ All packages are installed but some tests failed.")
        print("  Check the errors above and reinstall problematic packages.")
        return 1
    else:
        print("✗ Some dependencies are missing.")
        print("  Install missing packages using the commands shown above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())