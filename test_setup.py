#!/usr/bin/env python3
"""
Test script to verify the FAANG project setup works correctly.
"""

import sys
import os

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import pandas as pd
        print("✓ pandas imported successfully")
    except ImportError as e:
        print(f"✗ pandas import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        return False
    
    try:
        import streamlit as st
        print("✓ streamlit imported successfully")
    except ImportError as e:
        print(f"✗ streamlit import failed: {e}")
        return False
    
    try:
        import mlflow
        print("✓ mlflow imported successfully")
    except ImportError as e:
        print(f"✗ mlflow import failed: {e}")
        return False
    
    try:
        import xgboost as xgb
        print("✓ xgboost imported successfully")
    except ImportError as e:
        print(f"✗ xgboost import failed: {e}")
        return False
    
    return True

def test_data_loading():
    """Test that the FAANG CSV can be loaded."""
    print("\nTesting data loading...")
    
    try:
        from src.utils.data_utils import load_faang_csv
        df = load_faang_csv("Faang.csv")
        print(f"✓ Data loaded successfully: {len(df)} rows, {len(df.columns)} columns")
        print(f"  Columns: {list(df.columns[:10])}...")
        return True
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        return False

def test_mlflow_setup():
    """Test MLflow setup without starting UI."""
    print("\nTesting MLflow setup...")
    
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("test-experiment")
        print("✓ MLflow configured successfully")
        return True
    except Exception as e:
        print(f"✗ MLflow setup failed: {e}")
        return False

def main():
    """Run all tests."""
    print("FAANG Project Setup Test")
    print("=" * 40)
    
    success = True
    
    # Test imports
    if not test_imports():
        success = False
    
    # Test data loading
    if not test_data_loading():
        success = False
    
    # Test MLflow setup
    if not test_mlflow_setup():
        success = False
    
    print("\n" + "=" * 40)
    if success:
        print("✓ All tests passed! Setup is ready.")
        print("\nNext steps:")
        print("1. Run training: python train.py --csv Faang.csv")
        print("2. Launch app: streamlit run app.py")
    else:
        print("✗ Some tests failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
