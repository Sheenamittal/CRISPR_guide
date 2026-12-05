#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 Guide RNA Efficiency Prediction
Hyperparameter Tuning Script for MERF
*** NOW WITH ADVANCED FEATURE ENGINEERING ***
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

# --- NEW FEATURE LIST ---
# Define the list of new gene-context features we want to find,
# based on the list from your MERF_crispri.py script.
CONTEXT_FEATURES = [
    "gene_GC_content", "distance_operon", "distance_operon_perc",
    "operon_downstream_genes", "ess_gene_operon", "gene_length",
    "gene_expression_min", "gene_expression_max", "CAI"
]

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
def save_model_bundle(output_dir, estimator=None, headers=None, meta=None):
    os.makedirs(output_dir, exist_ok=True)
    meta = meta or {}
    meta.setdefault("saved_at", datetime.utcnow().isoformat() + "Z")

    # Save estimator (which is the whole GridSearchCV.best_estimator_ pipeline)
    if estimator is not None:
        joblib.dump(estimator, os.path.join(output_dir, "estimator_pipeline.joblib"))
        meta["estimator_saved"] = "estimator_pipeline.joblib"

    # Save headers (now with real feature names)
    if headers is not None:
        with open(os.path.join(output_dir, "headers.json"), 'w') as fh:
            json.dump(list(headers), fh)
        meta["headers"] = True

    # Write metadata
    with open(os.path.join(output_dir, "metadata.json"), 'w') as fh:
        json.dump(meta, fh, indent=2)

    return output_dir


# MERF Model Implementation (Copied from your script)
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
            if g in cluster_map: # Handle potential unseen groups during CV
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


# DNA sequence encoding (Copied from your script)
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

# Load and preprocess datasets (This function is kept from your cas9 script)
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
            df = df.dropna(subset=['efficiency', 'sequence'])
            
            if df['efficiency'].max() > 1 or df['efficiency'].min() < 0:
                min_val = df['efficiency'].min()
                max_val = df['efficiency'].max()
                df['efficiency'] = (df['efficiency'] - min_val) / (max_val - min_val)
            
            all_data.append(df) # Appends the *entire* dataframe, keeping all columns
            print(f"  Loaded {name} dataset: {len(df)} entries")
        except Exception as e:
            print(f"Error loading {name} dataset: {str(e)}")
    
    if not all_data:
        print("Error: No valid datasets were loaded")
        sys.exit(1)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_df)} entries")
    return combined_df

# --- MODIFIED --- Feature extraction pipeline (now includes context features)
def prepare_data(df):
    """
    Process sequences AND context features from the dataframe.
    """
    print("Extracting features (Sequence + Gene Context)...")
    
    # Check which of our desired context features are actually in the dataframe
    available_context_features = [col for col in CONTEXT_FEATURES if col in df.columns]
    
    if not available_context_features:
        print("Warning: No additional context features found in CSVs. Falling back to sequence-only.")
        print(f"(Searched for: {CONTEXT_FEATURES})")
        print(f"Available columns are: {df.columns.tolist()}")
    else:
        print(f"Using {len(available_context_features)} context features: {available_context_features}")

    # Impute missing values for context features (replace NaN with 0)
    # StandardScaler in the pipeline will handle centering this.
    if available_context_features:
        df[available_context_features] = df[available_context_features].fillna(0)

    X = []
    y = []
    dataset_labels = []
    sequences = []
    
    # Generate headers for the sequence part
    # We must determine sequence length from the data
    temp_seq_len = df['sequence'].str.len().max() # Get max sequence length
    seq_headers = [f"seq_pos{i+1}_{nuc}" for i in range(temp_seq_len) for nuc in ['A','C','G','T']]
    
    # Generate the full list of ALL feature names in order
    all_headers = seq_headers + available_context_features
    
    for idx, row in df.iterrows():
        sequence = row['sequence'].upper()
        if pd.isna(sequence) or len(sequence) < 10: 
            continue
            
        try:
            # 1. Get sequence features (one-hot)
            seq_features = encode_sequence(sequence)
            
            # Pad sequences if they are shorter than the max length
            if len(seq_features) < len(seq_headers):
                padding = np.zeros(len(seq_headers) - len(seq_features))
                seq_features = np.concatenate([seq_features, padding])
            # Truncate if somehow longer (shouldn't happen if max is correct)
            elif len(seq_features) > len(seq_headers):
                seq_features = seq_features[:len(seq_headers)]

            # 2. Get context features
            if available_context_features:
                context_features_vals = row[available_context_features].values.astype(np.float64)
            else:
                context_features_vals = np.array([], dtype=np.float64) # Empty array if none found
            
            # 3. Concatenate all features into one vector
            all_features_vec = np.concatenate([seq_features, context_features_vals])
            
            X.append(all_features_vec)
            y.append(row['efficiency'])
            dataset_labels.append(row['dataset'])
            sequences.append(sequence)
            
        except Exception as e:
            print(f"Error processing row {idx} (seq: {sequence}): {str(e)}")
    
    X = np.array(X)
    y = np.array(y)
    
    # Check for shape mismatch (this is a critical debug step)
    if X.shape[1] != len(all_headers):
        print(f"FATAL ERROR: Feature matrix shape ({X.shape[1]}) does not match header length ({len(all_headers)}).")
        print("This may be due to inconsistent sequence lengths in your input files.")
        sys.exit(1)
        
    metadata = pd.DataFrame({
        'sequence': sequences,
        'efficiency': y,
        'dataset': dataset_labels
    })
    
    print(f"Feature extraction complete. X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y, metadata, all_headers

# --- MODIFIED --- Hyperparameter Tuning Function (now accepts headers)
def tune_merf_model(X, y, metadata, all_headers, args, log):
    """
    Performs GridSearchCV to find the best hyperparameters for the MERF model,
    using the new combined (sequence + context) feature matrix.
    """
    log("Starting Hyperparameter Tuning for MERF model (with advanced features)...")

    # 1. Define the parameter grid to search
    param_grid = {
        'model__n_estimators': [100, 200, 300],
        'model__min_samples_leaf': [2, 5, 10],
        'model__max_features': ['sqrt', 1.0] 
    }
    log(f"Parameter grid: {json.dumps(param_grid, indent=2)}")

    # 2. Create the Cross-Validation splitter
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)

    # 3. Create a scikit-learn Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', MERF(random_state=42)) 
    ])

    # 4. Create the GridSearchCV object
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=kf,
        scoring='r2', # We are optimizing for R-squared
        refit=True,  
        verbose=3,   
        n_jobs=-1    
    )

    # 5. Prepare the 'groups' data needed for the MERF model's fit method
    # We still use dataset for groups to correct for batch effects
    groups = metadata['dataset'].values
    
    fit_params = {'model__groups': groups}

    log("GridSearchCV is starting. This will take a long time...")
    # 6. Run the grid search on the new feature matrix
    grid_search.fit(X, y, **fit_params)

    log("GridSearchCV complete.")

    # 7. Log and save results
    log("\n--- Best Model Results ---")
    log(f"Best (average) R-squared (r2) score: {grid_search.best_score_:.4f}")
    log("Best Hyperparameters found:")
    log(json.dumps(grid_search.best_params_, indent=2))

    results_df = pd.DataFrame(grid_search.cv_results_)
    results_file = os.path.join(args.output, "tuning_results_with_features.csv")
    results_df.to_csv(results_file, index=False)
    log(f"Full tuning results saved to: {results_file}")

    # 8. Save the single best model (the complete pipeline)
    log("Saving the best model bundle...")
    best_model_pipeline = grid_search.best_estimator_
    
    save_model_bundle(
        os.path.join(args.output, 'final_best_merf_bundle_with_features'), 
        estimator=best_model_pipeline, 
        headers=all_headers,  # Pass the correct, complete header list
        meta={
            "model_type": "merf_tuned_pipeline_with_features",
            "best_cv_r2_score": grid_search.best_score_,
            "best_params": grid_search.best_params_,
            "features_used": all_headers
        }
    )
    log(f"Best model bundle saved to: {os.path.join(args.output, 'final_best_merf_bundle_with_features')}")
    log("You can now use this directory path for the -m argument in gRNA_design.py")

    return results_df

def main():
    start_time = time.time()
    
    parser = argparse.ArgumentParser(description="CRISPR-Cas9 Guide RNA Efficiency - MERF Hyperparameter Tuner (with Advanced Features)")
    parser.add_argument("-d", "--datasets", type=str, default='all', 
                        help="Comma-separated list of datasets to use, e.g. 'wang,doench,hart' or 'all'")
    parser.add_argument("-o", "--output", default="merf_feature_tuning_results", 
                        help="Output folder name (default: merf_feature_tuning_results)")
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
        
        # This now returns the complete headers list as well
        X, y, metadata, all_headers = prepare_data(data)
        
        # Pass everything to the tuning function
        tune_merf_model(X, y, metadata, all_headers, args, log)
        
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