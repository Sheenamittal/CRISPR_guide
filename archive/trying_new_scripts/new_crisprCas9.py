#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 Guide RNA Efficiency Prediction
Enhanced Hyperparameter Tuning Script for MERF with Proper Validation
*** ENHANCED WITH RIGOROUS STATISTICAL ANALYSIS ***
"""

import os
import sys
import time
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_error, r2_score, make_scorer
from sklearn.utils import resample

# Statistical analysis imports
from scipy import stats
from scipy.stats import spearmanr, pearsonr, ttest_rel, wilcoxon
import matplotlib.pyplot as plt
import seaborn as sns

# Joblib and JSON for model saving
import joblib
import json
from datetime import datetime

# Set seeds for reproducibility
np.random.seed(42)

# Enhanced context features
CONTEXT_FEATURES = [
    "gene_GC_content", "distance_operon", "distance_operon_perc",
    "operon_downstream_genes", "ess_gene_operon", "gene_length",
    "gene_expression_min", "gene_expression_max", "CAI",
    "distance_start_codon", "distance_start_codon_perc", "if_promoter",
    "MFE_hybrid_full", "MFE_hybrid_seed", "MFE_homodimer_guide", 
    "MFE_monomer_guide", "guide_GC_content", "homopolymers"
]

def setup_logger(output_dir):
    """Enhanced logging setup"""
    os.makedirs(output_dir, exist_ok=True)
    log_file = open(os.path.join(output_dir, 'enhanced_tuning_log.txt'), 'w')
    
    def log(message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        log_file.write(log_message + "\n")
        log_file.flush()
    
    return log, log_file

def calculate_confidence_interval(data, confidence=0.95):
    """Calculate confidence interval for data"""
    n = len(data)
    if n < 2:
        return np.nan, np.nan
    mean = np.mean(data)
    std_err = np.std(data, ddof=1) / np.sqrt(n)
    t_value = stats.t.ppf((1 + confidence) / 2, n - 1)
    margin = std_err * t_value
    return mean - margin, mean + margin

class GeneGroupCV:
    """Custom cross-validator that splits by genes, not individual guides"""
    def __init__(self, n_splits=5, shuffle=True, random_state=42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
    
    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("groups parameter is required for GeneGroupCV")
        
        unique_groups = np.unique(groups)
        kf = KFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
        
        for train_group_idx, test_group_idx in kf.split(unique_groups):
            train_groups = unique_groups[train_group_idx]
            test_groups = unique_groups[test_group_idx]
            
            train_mask = np.isin(groups, train_groups)
            test_mask = np.isin(groups, test_groups)
            
            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]
            
            yield train_indices, test_indices
    
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

class EnhancedMERF(BaseEstimator, RegressorMixin):
    """Enhanced Mixed Effects Random Forest with better error handling"""
    
    def __init__(self, n_estimators=100, min_samples_leaf=2, max_features=None,
                 max_iter=10, tol=1e-4, random_state=None, regularization=1e-6):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.regularization = regularization
        
        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state
        )
        self.is_fitted_ = False
        
    def fit(self, X, y, groups=None):
        """Fit the MERF model with enhanced error handling"""
        if groups is None:
            # If no groups provided, treat each sample as its own group
            groups = np.arange(len(y))
        
        self.X = X
        self.y = y
        self.cluster_ids = np.unique(groups)
        n_clusters = len(self.cluster_ids)
        cluster_map = {c: i for i, c in enumerate(self.cluster_ids)}
        n_samples = len(y)
        
        # Create design matrix for random effects
        self.Z = np.zeros((n_samples, n_clusters))
        for i, g in enumerate(groups):
            if g in cluster_map:
                self.Z[i, cluster_map[g]] = 1
        
        # Initialize random effects
        self.b = np.zeros(n_clusters)
        self.sigma2 = 1.0
        self.D = np.eye(n_clusters) * self.regularization
        
        # Initial fit of fixed effects
        self.rf.fit(X, y)
        
        # EM algorithm for mixed effects
        for iteration in range(self.max_iter):
            old_b = self.b.copy()
            
            try:
                self._estep()
                self._mstep()
            except np.linalg.LinAlgError:
                # If numerical issues, use regularization
                self._estep_regularized()
                self._mstep()
            
            # Check convergence
            if np.allclose(old_b, self.b, rtol=self.tol):
                break
        
        self.is_fitted_ = True
        return self
    
    def _estep(self):
        """E-step: Update random effects"""
        f = self.rf.predict(self.X)
        r = self.y - f
        ZtZ = self.Z.T @ self.Z
        ZtZ_reg = ZtZ + self.regularization * np.eye(ZtZ.shape[0])
        v_inv = np.linalg.inv(ZtZ_reg)
        self.b = v_inv @ self.Z.T @ r
    
    def _estep_regularized(self):
        """E-step with stronger regularization"""
        f = self.rf.predict(self.X)
        r = self.y - f
        ZtZ = self.Z.T @ self.Z
        # Stronger regularization
        reg_strength = max(1e-3, np.trace(ZtZ) / ZtZ.shape[0] * 1e-3)
        ZtZ_reg = ZtZ + reg_strength * np.eye(ZtZ.shape[0])
        v_inv = np.linalg.inv(ZtZ_reg)
        self.b = v_inv @ self.Z.T @ r
    
    def _mstep(self):
        """M-step: Update fixed effects and variance components"""
        # Update fixed effects
        y_adj = self.y - self.Z @ self.b
        self.rf.fit(self.X, y_adj)
        
        # Update variance components
        f = self.rf.predict(self.X)
        r = self.y - f - self.Z @ self.b
        self.sigma2 = np.maximum(1e-6, np.mean(r ** 2))
        self.D = np.diag(np.maximum(1e-6, self.b ** 2))
    
    def predict(self, X, groups=None):
        """Predict with optional random effects"""
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        y_pred = self.rf.predict(X)
        
        if groups is not None:
            # Add random effects if groups are provided
            Z_new = np.zeros((len(X), len(self.cluster_ids)))
            for i, g in enumerate(groups):
                if g in self.cluster_ids:
                    idx = np.where(self.cluster_ids == g)[0][0]
                    Z_new[i, idx] = 1
            y_pred += Z_new @ self.b
            
        return y_pred

def encode_sequence(sequence):
    """Enhanced DNA sequence encoding with ambiguity handling"""
    mapping = {
        'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 
        'T': [0, 0, 0, 1], 'U': [0, 0, 0, 1],  # Treat U as T
        'N': [0.25, 0.25, 0.25, 0.25],
        'R': [0.5, 0, 0.5, 0],  # A or G
        'Y': [0, 0.5, 0, 0.5],  # C or T
        'S': [0, 0.5, 0.5, 0],  # G or C
        'W': [0.5, 0, 0, 0.5],  # A or T
        'K': [0, 0, 0.5, 0.5],  # G or T
        'M': [0.5, 0.5, 0, 0],  # A or C
    }
    encoded = []
    sequence = sequence.upper()
    for nucleotide in sequence:
        encoded.extend(mapping.get(nucleotide, mapping['N']))
    return np.array(encoded)

def load_datasets_enhanced(dataset_paths, dataset_names):
    """Enhanced dataset loading with better error handling"""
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
            
            # Enhanced column mapping
            col_mappings = {
                'sequence': ['sequence', 'sgRNA', 'guide', 'spacer', 'target', 'gRNA'],
                'efficiency': ['efficiency', 'activity', 'score', 'cutting_efficiency', 
                              'indel_frequency', 'log2FC', 'logFC', 'fold_change'],
                'gene_id': ['geneid', 'gene_id', 'gene', 'target_gene']
            }
            
            for target_col, potential_cols in col_mappings.items():
                if target_col not in df.columns:
                    for alt_col in potential_cols:
                        if alt_col in df.columns:
                            df[target_col] = df[alt_col]
                            break
            
            # Validate required columns
            if not all(col in df.columns for col in ['sequence', 'efficiency']):
                print(f"Error: Could not find required columns in {name} dataset")
                continue
            
            # Clean and validate sequences
            df = df[df['sequence'].str.contains('^[ACGTUNRYSWKM]+$', case=False, na=False)]
            df['efficiency'] = pd.to_numeric(df['efficiency'], errors='coerce')
            df = df.dropna(subset=['efficiency', 'sequence'])
            
            # Normalize efficiency if needed
            if df['efficiency'].max() > 10 or df['efficiency'].min() < -10:
                # Assume log2FC values, no normalization needed
                pass
            elif df['efficiency'].max() > 1 or df['efficiency'].min() < 0:
                # Normalize to 0-1 range
                min_val = df['efficiency'].min()
                max_val = df['efficiency'].max()
                if max_val != min_val:
                    df['efficiency'] = (df['efficiency'] - min_val) / (max_val - min_val)
            
            # Add gene_id if missing
            if 'gene_id' not in df.columns and 'geneid' in df.columns:
                df['gene_id'] = df['geneid']
            elif 'gene_id' not in df.columns:
                df['gene_id'] = f"{name}_unknown"
            
            all_data.append(df)
            print(f"  Loaded {name} dataset: {len(df)} entries")
            
        except Exception as e:
            print(f"Error loading {name} dataset: {str(e)}")
            import traceback
            traceback.print_exc()
    
    if not all_data:
        print("Error: No valid datasets were loaded")
        sys.exit(1)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_df)} entries")
    print(f"Available features: {list(combined_df.columns)}")
    
    return combined_df

def prepare_data_enhanced(df, log_func):
    """Enhanced feature extraction with statistical validation"""
    log_func("Extracting features (Sequence + Gene Context + Statistical Validation)...")
    
    # Check which context features are available
    available_context_features = [col for col in CONTEXT_FEATURES if col in df.columns]
    
    if not available_context_features:
        log_func("Warning: No additional context features found. Using sequence-only features.")
        log_func(f"Searched for: {CONTEXT_FEATURES}")
        log_func(f"Available columns: {df.columns.tolist()}")
    else:
        log_func(f"Using {len(available_context_features)} context features: {available_context_features}")
    
    # Handle missing values more sophisticatedly
    if available_context_features:
        for feature in available_context_features:
            if df[feature].dtype in ['object']:
                # Categorical features
                df[feature] = df[feature].fillna('unknown')
            else:
                # Numerical features - use median imputation
                df[feature] = df[feature].fillna(df[feature].median())
    
    X = []
    y = []
    dataset_labels = []
    sequences = []
    gene_ids = []
    
    # Determine sequence length statistics
    seq_lengths = df['sequence'].str.len()
    max_seq_len = seq_lengths.max()
    min_seq_len = seq_lengths.min()
    median_seq_len = seq_lengths.median()
    
    log_func(f"Sequence length statistics: min={min_seq_len}, median={median_seq_len}, max={max_seq_len}")
    
    # Use median length for padding/truncation
    target_seq_len = int(median_seq_len)
    seq_headers = [f"seq_pos{i+1}_{nuc}" for i in range(target_seq_len) for nuc in ['A','C','G','T']]
    
    # Generate feature headers
    all_headers = seq_headers + available_context_features
    log_func(f"Total features: {len(all_headers)}")
    
    # Data quality metrics
    valid_sequences = 0
    invalid_sequences = 0
    
    for idx, row in df.iterrows():
        sequence = str(row['sequence']).upper()
        
        # Validate sequence
        if pd.isna(sequence) or len(sequence) < 10:
            invalid_sequences += 1
            continue
            
        try:
            # Encode sequence with length normalization
            seq_features = encode_sequence(sequence)
            
            # Normalize sequence length
            target_length = target_seq_len * 4  # 4 nucleotides
            if len(seq_features) < target_length:
                # Pad with zeros
                padding = np.zeros(target_length - len(seq_features))
                seq_features = np.concatenate([seq_features, padding])
            elif len(seq_features) > target_length:
                # Truncate
                seq_features = seq_features[:target_length]
            
            # Get context features
            if available_context_features:
                context_vals = row[available_context_features].values
                # Convert to float, handling any remaining non-numeric values
                context_features_vals = []
                for val in context_vals:
                    try:
                        context_features_vals.append(float(val))
                    except (ValueError, TypeError):
                        context_features_vals.append(0.0)
                context_features_vals = np.array(context_features_vals)
            else:
                context_features_vals = np.array([])
            
            # Combine features
            all_features_vec = np.concatenate([seq_features, context_features_vals])
            
            X.append(all_features_vec)
            y.append(row['efficiency'])
            dataset_labels.append(row['dataset'])
            sequences.append(sequence)
            
            # Handle gene_id
            if 'gene_id' in row:
                gene_ids.append(row['gene_id'])
            elif 'geneid' in row:
                gene_ids.append(row['geneid'])
            else:
                gene_ids.append(f"gene_{idx}")
            
            valid_sequences += 1
            
        except Exception as e:
            log_func(f"Error processing row {idx} (seq: {sequence[:20]}...): {str(e)}")
            invalid_sequences += 1
    
    X = np.array(X)
    y = np.array(y)
    gene_ids = np.array(gene_ids)
    
    log_func(f"Data processing complete: {valid_sequences} valid, {invalid_sequences} invalid sequences")
    log_func(f"Final feature matrix shape: {X.shape}")
    log_func(f"Target variable shape: {y.shape}")
    log_func(f"Target variable statistics: mean={np.mean(y):.3f}, std={np.std(y):.3f}")
    
    # Validate feature matrix
    if X.shape[1] != len(all_headers):
        log_func(f"ERROR: Feature matrix shape ({X.shape[1]}) != header length ({len(all_headers)})")
        raise ValueError("Feature matrix dimension mismatch")
    
    # Check for invalid values
    if np.any(np.isnan(X)):
        log_func("Warning: NaN values found in feature matrix, replacing with 0")
        X = np.nan_to_num(X)
    
    if np.any(np.isinf(X)):
        log_func("Warning: Infinite values found in feature matrix, replacing with finite values")
        X = np.nan_to_num(X)