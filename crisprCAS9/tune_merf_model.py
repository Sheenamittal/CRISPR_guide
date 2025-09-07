#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 Guide RNA Efficiency Prediction
Hyperparameter Tuning Script for MERF
"""

import os
import sys
import time
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin

# Joblib and JSON for model saving
import joblib
import json
from datetime import datetime

# Set seeds for reproducibility
np.random.seed(42)

# Set up logger
def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_file = open(os.path.join(output_dir, 'log_tuning.txt'), 'w')
    
    def log(message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        log_file.write(log_message + "\n")
        log_file.flush()
    
    return log, log_file


# Helper: save a model bundle (estimator + scaler + headers + metadata)
# NOTE: This will now save the entire pipeline
def save_model_bundle(output_dir, estimator=None, headers=None, meta=None):
    os.makedirs(output_dir, exist_ok=True)
    meta = meta or {}
    meta.setdefault("saved_at", datetime.utcnow().isoformat() + "Z")

    # Save estimator (which is now the whole GridSearchCV.best_estimator_ pipeline)
    if estimator is not None:
        joblib.dump(estimator, os.path.join(output_dir, "estimator_pipeline.joblib"))
        meta["estimator_saved"] = "estimator_pipeline.joblib"

    # Save headers
    if headers is not None:
        with open(os.path.join(output_dir, "headers.json"), 'w') as fh:
            json.dump(list(headers), fh)
        meta["headers"] = True

    # Write metadata
    with open(os.path.join(output_dir, "metadata.json"), 'w') as fh:
        json.dump(meta, fh, indent=2)

    return output_dir


# MERF Model Implementation (Copied directly from your model.py)
class MERF(BaseEstimator, RegressorMixin):
    """Mixed Effects Random Forest."""
    
    def __init__(self, n_estimators=100, min_samples_leaf=2, max_features=None,
                 max_iter=10, tol=1e-4, random_state=None):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state
        )
        self.cluster_ids = None
        self.b = None
        self.Z = None
        self.sigma2 = None
        self.D = None
        
    def fit(self, X, y, groups): # Requires 'groups' parameter
        self.X = X
        self.y = y
        self.cluster_ids = np.unique(groups)
        n_clusters = len(self.cluster_ids)
        cluster_map = {c: i for i, c in enumerate(self.cluster_ids)}
        n_samples = len(y)
        self.Z = np.zeros((n_samples, n_clusters))
        for i, g in enumerate(groups):
            self.Z[i, cluster_map[g]] = 1
        self.b = np.zeros(n_clusters)
        self.sigma2 = 1.0
        self.D = np.eye(n_clusters)
        self.rf.fit(X, y)
        
        for i in range(self.max_iter):
            old_b = self.b.copy()
            self._estep()
            self._mstep()
            if np.allclose(old_b, self.b, rtol=self.tol):
                break
        return self
    
    def _estep(self):
        f = self.rf.predict(self.X)
        r = self.y - f
        ZtZ = self.Z.T @ self.Z
        n_clusters = len(self.cluster_ids)
        ridge_lambda = 1e-6
        v_inv = np.linalg.inv(ZtZ + ridge_lambda * np.eye(n_clusters))
        self.b = v_inv @ self.Z.T @ r
    
    def _mstep(self):
        y_adj = self.y - self.Z @ self.b
        self.rf.fit(self.X, y_adj)
        f = self.rf.predict(self.X)
        r = self.y - f - self.Z @ self.b
        self.sigma2 = np.mean(r ** 2)
        self.D = np.diag(np.maximum(1e-6, self.b ** 2))
    
    def predict(self, X, groups=None):
        y_pred = self.rf.predict(X)
        if groups is not None:
            Z_new = np.zeros((len(X), len(self.cluster_ids)))
            for i, g in enumerate(groups):
                if g in self.cluster_ids:
                    idx = np.where(self.cluster_ids == g)[0][0]
                    Z_new[i, idx] = 1
            y_pred += Z_new @ self.b
        return y_pred


# DNA sequence encoding (Copied directly from your model.py)
def encode_sequence(sequence):
    mapping = {
        'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 
        'T': [0, 0, 0, 1], 'N': [0.25, 0.25, 0.25, 0.25]
    }
    encoded = []
    sequence = sequence.upper()
    for nucleotide in sequence:
        encoded.extend(mapping.get(nucleotide, mapping['N']))
    return np.array(encoded)

# Load and preprocess datasets (Copied directly from your model.py)
def load_datasets(dataset_paths, dataset_names):
    if dataset_names == 'all':
        dataset_names = list(dataset_paths.keys())
    else:
        dataset_names = dataset_names.split(',')
    
    all_data = []
    print(f"Loading datasets: {', '.join(dataset_names)}")
    
    for name in dataset_names:
        if name not in dataset_paths:
            print(f"Warning: Dataset '{name}' not found, skipping.")
            continue
        try:
            df = pd.read_csv(dataset_paths[name], sep='\t')
            df['dataset'] = name
            col_mappings = {
                'sequence': ['sequence', 'sgRNA', 'guide', 'spacer', 'target'],
                'efficiency': ['efficiency', 'activity', 'score', 'cutting_efficiency', 'indel_frequency', 'log2FC']
            }
            for target_col, potential_cols in col_mappings.items():
                if target_col not in df.columns:
                    for alt_col in potential_cols:
                        if alt_col in df.columns:
                            df[target_col] = df[alt_col]
                            break
            
            if not all(col in df.columns for col in ['sequence', 'efficiency']):
                print(f"Error: Could not find required columns in {name} dataset")
                continue
            
            df = df[df['sequence'].str.contains('^[ACGTN]+$', case=False)]
            df['efficiency'] = pd.to_numeric(df['efficiency'], errors='coerce')
            df = df.dropna(subset=['efficiency'])
            
            if df['efficiency'].max() > 1 or df['efficiency'].min() < 0:
                min_val = df['efficiency'].min()
                max_val = df['efficiency'].max()
                df['efficiency'] = (df['efficiency'] - min_val) / (max_val - min_val)
            
            all_data.append(df)
            print(f"  Loaded {name} dataset: {len(df)} entries")
        except Exception as e:
            print(f"Error loading {name} dataset: {str(e)}")
    
    if not all_data:
        print("Error: No valid datasets were loaded")
        sys.exit(1)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_df)} entries")
    return combined_df

# Feature extraction pipeline (Copied directly from your model.py)
def prepare_data(df):
    print("Extracting features from sequences...")
    X = []
    y = []
    dataset_labels = []
    sequences = []
    
    for idx, row in df.iterrows():
        sequence = row['sequence'].upper()
        if len(sequence) < 10: continue
        try:
            features = encode_sequence(sequence)
            X.append(features)
            y.append(row['efficiency'])
            dataset_labels.append(row['dataset'])
            sequences.append(sequence)
        except Exception as e:
            print(f"Error processing sequence {idx}: {str(e)}")
    
    X = np.array(X)
    y = np.array(y)
    metadata = pd.DataFrame({'sequence': sequences, 'efficiency': y, 'dataset': dataset_labels})
    print(f"Feature extraction complete. X shape: {X.shape}, y shape: {y.shape}")
    return X, y, metadata

# --- NEW --- Hyperparameter Tuning Function
def tune_merf_model(X, y, metadata, args, log):
    """
    Performs GridSearchCV to find the best hyperparameters for the MERF model.
    """
    log("Starting Hyperparameter Tuning for MERF model...")

    # 1. Define the parameter grid to search
    # --- THIS IS THE SECTION TO EDIT TO TRY MORE PARAMETERS ---
    # WARNING: Adding more options will significantly increase compute time.
    param_grid = {
        'model__n_estimators': [100, 200, 300],
        'model__min_samples_leaf': [2, 5, 10],
        'model__max_features': ['sqrt', 1.0] # 'sqrt' = sqrt(n_features), 1.0 = all features
    }
    log(f"Parameter grid: {json.dumps(param_grid, indent=2)}")

    # 2. Create the Cross-Validation splitter (same as your original script)
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)

    # 3. Create a scikit-learn Pipeline
    # This bundles the scaler and model, so scaling happens correctly inside each CV fold
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', MERF(random_state=42)) # Base model
    ])

    # 4. Create the GridSearchCV object
    # We will score on 'r2' (R-squared) as it's what you noticed was low.
    # We can also add 'neg_root_mean_squared_error' and spearman (requires custom scorer)
    # For now, let's optimize for R-squared.
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=kf,
        scoring='r2',
        refit=True,  # Automatically retrains the best model on ALL data at the end
        verbose=3,   # This will print updates to your console
        n_jobs=-1    # Use all available CPU cores
    )

    # 5. Prepare the 'groups' data needed for the MERF model's fit method
    groups = metadata['dataset'].values
    
    # This is how we pass the 'groups' data down to the 'model' step of the pipeline
    fit_params = {'model__groups': groups}

    log("GridSearchCV is starting. This will take a long time...")
    # 6. Run the grid search
    grid_search.fit(X, y, **fit_params)

    log("GridSearchCV complete.")

    # 7. Log and save results
    log("\n--- Best Model Results ---")
    log(f"Best R-squared (r2) score: {grid_search.best_score_:.4f}")
    log("Best Hyperparameters found:")
    log(json.dumps(grid_search.best_params_, indent=2))

    # Save all tuning results to a CSV file
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_file = os.path.join(args.output, "tuning_results.csv")
    results_df.to_csv(results_file, index=False)
    log(f"Full tuning results saved to: {results_file}")

    # 8. Save the single best model (the complete pipeline)
    # This is the final model, retrained on all data, ready for prediction.
    log("Saving the best model bundle...")
    best_model_pipeline = grid_search.best_estimator_
    headers = [f"feature_{i}" for i in range(X.shape[1])]
    
    save_model_bundle(
        os.path.join(args.output, 'final_best_merf_bundle'), 
        estimator=best_model_pipeline, 
        headers=headers, 
        meta={
            "model_type": "merf_tuned_pipeline",
            "best_cv_r2_score": grid_search.best_score_,
            "best_params": grid_search.best_params_
        }
    )
    log(f"Best model bundle saved to: {os.path.join(args.output, 'final_best_merf_bundle')}")
    log("You can now use this directory path for the -m argument in gRNA_design.py")

    return results_df

def main():
    start_time = time.time()
    
    parser = argparse.ArgumentParser(description="CRISPR-Cas9 Guide RNA Efficiency - MERF Hyperparameter Tuner")
    parser.add_argument("-d", "--datasets", type=str, default='all', 
                        help="Comma-separated list of datasets to use, e.g. 'wang,doench,hart' or 'all'")
    parser.add_argument("-o", "--output", default="merf_tuning_results", 
                        help="Output folder name (default: merf_tuning_results)")
    parser.add_argument("-f", "--folds", type=int, default=5,
                        help="Number of cross-validation folds (default: 5)")
    
    args = parser.parse_args()
    
    try:
        os.makedirs(args.output, exist_ok=True)
    except Exception as e:
        print(f"Error creating output directory: {str(e)}")
        sys.exit(1)
    
    log, log_file = setup_logger(args.output)
    
    log(f"Script started: {sys.argv[0]}")
    log(f"Arguments: {args}")
    
    # Dataset paths - from your original script
    DATASET_PATHS = {
        'cui': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E18_Cui.csv', 
        'wang': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/Wang_dataset.csv',
        'rousset': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E75_Rousset.csv'
    }
    
    try:
        data = load_datasets(DATASET_PATHS, args.datasets)
        X, y, metadata = prepare_data(data)
        
        # Run the new tuning function
        tune_merf_model(X, y, metadata, args, log)
        
        elapsed_time = time.time() - start_time
        log(f"\nScript execution completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        
    except Exception as e:
        log(f"Error in execution: {str(e)}")
        import traceback
        log(traceback.format_exc())
    
    finally:
        log_file.close()

if __name__ == "__main__":
    main()