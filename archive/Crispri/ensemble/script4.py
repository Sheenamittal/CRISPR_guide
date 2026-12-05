"""
Ensemble Model for CRISPRi Guide Efficiency Prediction (FIXED VERSION)
========================================================================
Combines three complementary approaches with proper regularization:
1. MERF: Handles hierarchical structure (guides in genes)
2. XGBoost: Captures feature interactions
3. Simple CNN: Learns sequence patterns

FIXES:
- Added aggressive regularization to prevent overfitting
- Organized plots into train_graphs/ and test_graphs/ subdirectories
- Fixed MERF validation split bug
- Fixed index misalignment issues
- Added proper model cleanup between folds
- Fixed feature importance extraction
- Added checkpoint saving

Usage:
    python ensemble_crispri_fixed.py --datasets ./0_Datasets/*.csv -o results_ensemble
"""

import os
import sys
import time
import logging
import pickle
import warnings
import argparse
from collections import defaultdict
import statistics
import gc

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import xgboost as xgb
from merf import MERF

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

warnings.filterwarnings('ignore')
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif'] = 'Arial'
mpl.rcParams['font.size'] = 14

# ==================== FEATURE ENGINEERING ====================

def one_hot_encode_sequence(sequence):
    """One-hot encode DNA sequence - matches reference implementation."""
    integer_encoded = np.zeros([len(sequence), 4], dtype=np.float64)
    nts = ['A', 'T', 'C', 'G']
    for i in range(len(sequence)):
        if sequence[i] in nts:
            integer_encoded[i, nts.index(sequence[i])] = 1
    sequence_one_hot_encoded = integer_encoded.flatten()
    return sequence_one_hot_encoded


def extract_sequence_features(sequence):
    """Extract k-mer and positional features."""
    features = {}
    
    # GC content
    features['GC_content'] = (sequence.count('G') + sequence.count('C')) / max(len(sequence), 1)
    
    # Dinucleotide frequencies
    for nt1 in 'ATCG':
        for nt2 in 'ATCG':
            dinuc = nt1 + nt2
            features[f'dinuc_{dinuc}'] = sequence.count(dinuc) / max(len(sequence) - 1, 1)
    
    # Position-specific GC
    seq_len = len(sequence)
    if seq_len >= 20:
        features['GC_5prime'] = (sequence[:10].count('G') + sequence[:10].count('C')) / 10
        features['GC_3prime'] = (sequence[-10:].count('G') + sequence[-10:].count('C')) / 10
        features['GC_middle'] = (sequence[10:20].count('G') + sequence[10:20].count('C')) / 10
    else:
        features['GC_5prime'] = features['GC_content']
        features['GC_3prime'] = features['GC_content']
        features['GC_middle'] = features['GC_content']
    
    return features


def process_dataframe(df):
    """Process and feature engineer the input dataframe."""
    
    logging.info(f"Available columns: {df.columns.tolist()[:20]}...")
    
    # Filter for essential genes (if columns exist)
    initial_size = len(df)
    if 'gene_essentiality' in df.columns:
        df = df[df['gene_essentiality']==1].copy()
        logging.info(f"After gene_essentiality filter: {len(df)} samples")
    
    if 'intergenic' in df.columns:
        df = df[df['intergenic']==0].copy()
        logging.info(f"After intergenic filter: {len(df)} samples")
    
    if 'coding_strand' in df.columns:
        df = df[df['coding_strand']==1].copy()
        logging.info(f"After coding_strand filter: {len(df)} samples")
    
    # Find the correct column names
    sequence_col = None
    target_col = None
    
    for col in ['sequence_30nt', 'sequence', 'seq', 'guide_sequence']:
        if col in df.columns:
            sequence_col = col
            break
    
    for col in ['log2FC', 'log2fc', 'activity', 'efficiency', 'score']:
        if col in df.columns:
            target_col = col
            break
    
    if sequence_col is None or target_col is None:
        raise ValueError(f"Could not find required columns. Available: {df.columns.tolist()}")
    
    logging.info(f"Using sequence column: {sequence_col}, target column: {target_col}")
    
    # Drop rows with missing critical values
    df = df.dropna(subset=[target_col, sequence_col]).copy()
    logging.info(f"After dropna: {len(df)} samples")
    
    # Find geneid column
    geneid_col = None
    for col in ['geneid', 'gene_id', 'gene', 'target_gene']:
        if col in df.columns:
            geneid_col = col
            break
    
    if geneid_col is None:
        logging.warning("No geneid column found, creating synthetic gene IDs")
        df['geneid'] = df.index // 10
        geneid_col = 'geneid'
    
    # Calculate gene-level statistics (per dataset)
    df['median'] = 0.0
    df['nr_guides'] = 0
    
    for dataset in df['dataset'].unique():
        dataset_mask = df['dataset'] == dataset
        dataset_df = df[dataset_mask]
        
        for geneid in dataset_df[geneid_col].unique():
            gene_mask = dataset_mask & (df[geneid_col] == geneid)
            gene_values = df.loc[gene_mask, target_col].values
            median = np.median(gene_values)
            nr_guides = len(gene_values)
            df.loc[gene_mask, 'median'] = median
            df.loc[gene_mask, 'nr_guides'] = nr_guides
    
    # Keep only genes with >= 5 guides
    df = df[df['nr_guides'] >= 5].copy()
    logging.info(f"After nr_guides >= 5 filter: {len(df)} samples")
    
    # Prepare numeric gene IDs for clustering
    def convert_geneid(x):
        if isinstance(x, str):
            if x.startswith('b'):
                try:
                    return int(x[1:])
                except:
                    return hash(x) % 1000000
            else:
                try:
                    return int(x)
                except:
                    return hash(x) % 1000000
        elif isinstance(x, (int, float)):
            return int(x)
        else:
            return hash(str(x)) % 1000000
    
    df['geneid_numeric'] = df[geneid_col].apply(convert_geneid)
    df['clusters'] = df['geneid_numeric']
    
    # Reset index to ensure proper alignment
    df = df.reset_index(drop=True)
    
    # One-hot encode sequences and extract features
    sequence_encoded = []
    for idx in df.index:
        seq = str(df.loc[idx, sequence_col])[:30]
        
        # Pad if too short
        if len(seq) < 30:
            seq = seq + 'N' * (30 - len(seq))
        
        encoded = one_hot_encode_sequence(seq)
        sequence_encoded.append(encoded)
        
        # Extract k-mer features
        seq_features = extract_sequence_features(seq)
        for feat_name, feat_val in seq_features.items():
            df.loc[idx, feat_name] = feat_val
    
    # Add dataset indicators (dummy encoding)
    num_datasets = len(df['dataset'].unique())
    for dataset in range(1, num_datasets):
        df[f'dataset_{dataset}'] = (df['dataset'] == dataset).astype(int)
    
    # Define gene features (for random effects Z matrix)
    gene_features = []
    
    # Core gene features
    for feat in ['gene_GC_content', 'gene_length']:
        if feat in df.columns:
            gene_features.append(feat)
    
    # Optional gene features
    for feat in ['gene_expression_min', 'gene_expression_max', 'distance_operon',
                 'distance_operon_perc', 'operon_downstream_genes', 'ess_gene_operon']:
        if feat in df.columns:
            gene_features.append(feat)
    
    # Dataset indicators
    for i in range(1, num_datasets):
        gene_features.append(f'dataset_{i}')
    
    # Define guide features (for fixed effects X matrix)
    guide_features = []
    
    # Sequence composition features
    for feat in ['GC_content', 'GC_5prime', 'GC_3prime', 'GC_middle']:
        if feat in df.columns:
            guide_features.append(feat)
    
    # Dinucleotide features
    for nt1 in 'ATCG':
        for nt2 in 'ATCG':
            feat = f'dinuc_{nt1}{nt2}'
            if feat in df.columns:
                guide_features.append(feat)
    
    # Position features
    for feat in ['distance_start_codon', 'distance_start_codon_perc']:
        if feat in df.columns:
            guide_features.append(feat)
    
    # Thermodynamic features
    for feat in ['MFE_hybrid_seed', 'MFE_homodimer_guide', 'MFE_hybrid_full', 
                 'MFE_monomer_guide', 'deltaG_binding', 'deltaG_exchange']:
        if feat in df.columns:
            guide_features.append(feat)
    
    # Fill missing values with median
    all_features = gene_features + guide_features
    for feat in all_features:
        if feat in df.columns and df[feat].isna().any():
            median_val = df[feat].median()
            if pd.isna(median_val):
                median_val = 0.0
            df[feat].fillna(median_val, inplace=True)
    
    # Create guide feature matrix (X)
    X_guide_numeric = df[guide_features].copy() if guide_features else pd.DataFrame(index=df.index)
    
    # Add one-hot encoded sequence
    sequence_columns = [f'sequence_{i+1}_{nt}' for i in range(30) for nt in ['A', 'T', 'C', 'G']]
    sequence_df = pd.DataFrame(sequence_encoded, index=df.index, columns=sequence_columns)
    
    X_guide = pd.concat([X_guide_numeric, sequence_df], axis=1)
    
    # Create gene feature matrix (Z)
    X_gene = df[gene_features].copy() if gene_features else pd.DataFrame(index=df.index)
    
    y = df[target_col].values
    clusters = df['clusters'].values
    guideids = df['geneid_numeric'].values
    dataset_col = df['dataset'].values
    medians = df['median'].values
    
    logging.info(f"Final dataset: {len(df)} samples")
    logging.info(f"Number of genes: {len(np.unique(clusters))}")
    logging.info(f"Guide features: {len(X_guide.columns)}")
    logging.info(f"Gene features: {len(X_gene.columns)}")
    
    return X_gene, X_guide, y, gene_features, list(X_guide.columns), guideids, clusters, medians, dataset_col, df


# ==================== MODEL 1: MERF (REGULARIZED) ====================

class MERFModel:
    """MERF (Mixed Effects Random Forest) wrapper with proper regularization."""
    
    def __init__(self, n_estimators=300, max_iterations=10, random_state=42):
        # REGULARIZED: Reduced trees, limited depth, higher min_samples
        self.estimator = RandomForestRegressor(
            n_estimators=n_estimators,  # Reduced from 500
            max_depth=15,  # LIMITED DEPTH (was None)
            max_features=0.3,
            min_samples_split=20,  # Increased from 10
            min_samples_leaf=10,  # Increased from 4
            bootstrap=True,
            criterion='friedman_mse',
            max_samples=0.8,  # NEW: Bootstrap sample size
            n_jobs=-1,
            random_state=random_state
        )
        self.max_iterations = max_iterations
        self.model = None
        self.scaler_numeric = StandardScaler()
        self.numeric_gene_features = None
        self.categorical_gene_features = None
    
    def fit(self, X_guide, X_gene, clusters, y, gene_features, 
            X_val_guide=None, X_val_gene=None, clusters_val=None, y_val=None):
        """Train MERF model with external validation."""
        # Separate numeric and categorical gene features
        self.numeric_gene_features = [f for f in gene_features if 'dataset' not in f]
        self.categorical_gene_features = [f for f in gene_features if 'dataset' in f]
        
        # Convert to pandas Series with proper index alignment
        if not isinstance(clusters, pd.Series):
            clusters = pd.Series(clusters, index=X_guide.index)
        
        # Ensure y is numpy array
        y = y if isinstance(y, np.ndarray) else y.values
        
        # Scale gene features (Z matrix)
        if len(self.numeric_gene_features) > 0:
            Z_train = np.c_[
                self.scaler_numeric.fit_transform(X_gene[self.numeric_gene_features]),
                X_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.array([]).reshape(len(X_gene), 0)
            ]
        else:
            Z_train = X_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.ones((len(X_gene), 1))
        
        # FIXED: Use provided validation or create proper split
        if X_val_guide is not None and X_val_gene is not None:
            # Use provided validation
            if not isinstance(clusters_val, pd.Series):
                clusters_val = pd.Series(clusters_val, index=X_val_guide.index)
            
            y_val = y_val if isinstance(y_val, np.ndarray) else y_val.values
            
            if len(self.numeric_gene_features) > 0:
                Z_val = np.c_[
                    self.scaler_numeric.transform(X_val_gene[self.numeric_gene_features]),
                    X_val_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.array([]).reshape(len(X_val_gene), 0)
                ]
            else:
                Z_val = X_val_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.ones((len(X_val_gene), 1))
            
            logging.info(f"Training MERF with provided validation")
            logging.info(f"  Train: {len(X_guide)} samples, {len(clusters.unique())} genes")
            logging.info(f"  Val: {len(X_val_guide)} samples, {len(clusters_val.unique())} genes")
            
            self.model = MERF(self.estimator, max_iterations=self.max_iterations)
            self.model.fit(
                X_guide.values, Z_train, clusters, y,
                X_val_guide.values, Z_val, clusters_val, y_val
            )
        else:
            # Create internal validation split (gene-level)
            unique_clusters = clusters.unique()
            n_val = max(10, int(len(unique_clusters) * 0.15))
            val_clusters = np.random.choice(unique_clusters, n_val, replace=False)
            
            val_mask = clusters.isin(val_clusters)
            train_mask = ~val_mask
            
            logging.info(f"Creating internal validation split")
            logging.info(f"  Train: {train_mask.sum()} samples, {clusters[train_mask].nunique()} genes")
            logging.info(f"  Val: {val_mask.sum()} samples, {clusters[val_mask].nunique()} genes")
            
            self.model = MERF(self.estimator, max_iterations=self.max_iterations)
            self.model.fit(
                X_guide.values[train_mask], Z_train[train_mask], clusters[train_mask], y[train_mask],
                X_guide.values[val_mask], Z_train[val_mask], clusters[val_mask], y[val_mask]
            )
    
    def predict(self, X_guide, X_gene=None, clusters=None):
        """Predict using MERF fixed-effect model only."""
        return self.model.trained_fe_model.predict(X_guide.values)
    
    def predict_full(self, X_guide, X_gene, clusters):
        """Predict using full MERF model (fixed + random effects)."""
        # Scale gene features
        if len(self.numeric_gene_features) > 0:
            Z = np.c_[
                self.scaler_numeric.transform(X_gene[self.numeric_gene_features]),
                X_gene[self.categorical_gene_features].values
            ]
        else:
            Z = X_gene[self.categorical_gene_features].values
        
        if not isinstance(clusters, pd.Series):
            clusters = pd.Series(clusters, index=X_guide.index)
        
        return self.model.predict(X_guide.values, Z, clusters)
    
    def get_feature_importance(self):
        """Get feature importance from MERF."""
        return self.model.trained_fe_model.feature_importances_
    
    def get_random_effects(self):
        """Get random effects coefficients."""
        return self.model.trained_b


# ==================== MODEL 2: XGBoost (REGULARIZED) ====================

class XGBoostModel:
    """XGBoost wrapper with stronger regularization."""
    
    def __init__(self, params=None):
        if params is None:
            # REGULARIZED: Stronger penalties, early stopping
            self.params = {
                'objective': 'reg:squarederror',
                'max_depth': 5,  # Reduced from 6
                'learning_rate': 0.03,  # Reduced from 0.05
                'n_estimators': 1000,  # Increased for early stopping
                'subsample': 0.7,  # Reduced from 0.8
                'colsample_bytree': 0.7,  # Reduced from 0.8
                'min_child_weight': 5,  # Increased from 3
                'gamma': 0.3,  # Increased from 0.1
                'reg_alpha': 0.5,  # Increased from 0.1 (L1)
                'reg_lambda': 2.0,  # Increased from 1.0 (L2)
                'random_state': 42,
                'n_jobs': -1,
                'early_stopping_rounds': 50
            }
        else:
            self.params = params
        self.model = None
        self.best_iteration = None
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model with early stopping."""
        early_stopping = self.params.pop('early_stopping_rounds', 50)
        
        self.model = xgb.XGBRegressor(**self.params)
        
        if X_val is not None and y_val is not None:
            self.model.set_params(early_stopping_rounds=early_stopping)
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)]
            )
            self.best_iteration = self.model.best_iteration
            logging.info(f"  XGBoost best iteration: {self.best_iteration}")
        else:
            self.model.fit(X_train, y_train)
        
        # Restore parameter
        self.params['early_stopping_rounds'] = early_stopping
    
    def predict(self, X):
        """Predict using XGBoost."""
        if self.best_iteration is not None:
            return self.model.predict(X, iteration_range=(0, self.best_iteration))
        return self.model.predict(X)
    
    def get_feature_importance(self):
        """Get feature importance."""
        return self.model.feature_importances_


# ==================== MODEL 3: CNN (REGULARIZED) ====================

class SimpleCNNDataset(Dataset):
    """Dataset for CNN."""
    
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SimpleCNN(nn.Module):
    """Simple 1D CNN with stronger regularization."""
    
    def __init__(self, input_dim, hidden_dim=64, dropout=0.5):
        super(SimpleCNN, self).__init__()
        
        # Reduced capacity for regularization
        self.conv1 = nn.Conv1d(1, hidden_dim, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.pool1 = nn.MaxPool1d(2)
        self.dropout_conv1 = nn.Dropout(dropout * 0.5)  # NEW
        
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.pool2 = nn.MaxPool1d(2)
        self.dropout_conv2 = nn.Dropout(dropout * 0.5)  # NEW
        
        self.conv3 = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=3, padding=1)  # Reduced from *4
        self.bn3 = nn.BatchNorm1d(hidden_dim * 2)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout2 = nn.Dropout(dropout * 0.7)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Conv1d) or isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(self, x):
        x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout_conv1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout_conv2(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        
        x = self.global_pool(x)
        x = x.squeeze(-1)
        
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        return x.squeeze(-1)


class CNNModel:
    """CNN wrapper with improved regularization."""
    
    def __init__(self, input_dim, hidden_dim=64, dropout=0.5, lr=0.0005, 
                 epochs=100, batch_size=128):
        self.model = SimpleCNN(input_dim, hidden_dim, dropout)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train CNN model with early stopping."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        train_dataset = SimpleCNNDataset(X_train_scaled, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, 
                                 shuffle=True, num_workers=0, pin_memory=True)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_dataset = SimpleCNNDataset(X_val_scaled, y_val)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size,
                                   shuffle=False, num_workers=0, pin_memory=True)
        
        # Increased weight decay for regularization
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, 
                                     weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 20  # Increased patience
        best_model_state = None
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)
                
                optimizer.zero_grad()
                predictions = self.model(X_batch)
                loss = criterion(predictions, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item() * len(X_batch)
            
            train_loss /= len(train_dataset)
            
            if X_val is not None:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch = X_batch.to(self.device, non_blocking=True)
                        y_batch = y_batch.to(self.device, non_blocking=True)
                        predictions = self.model(X_batch)
                        loss = criterion(predictions, y_batch)
                        val_loss += loss.item() * len(X_batch)
                
                val_loss /= len(val_dataset)
                scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logging.info(f"  CNN early stopping at epoch {epoch+1}")
                    break
                
                if (epoch + 1) % 20 == 0:
                    logging.info(f"  CNN Epoch {epoch+1}/{self.epochs} - "
                               f"Train: {train_loss:.4f}, Val: {val_loss:.4f}")
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
    
    def predict(self, X):
        """Predict using CNN."""
        X_scaled = self.scaler.transform(X)
        dataset = SimpleCNNDataset(X_scaled, np.zeros(len(X)))
        loader = DataLoader(dataset, batch_size=self.batch_size, 
                          shuffle=False, num_workers=0, pin_memory=True)
        
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                preds = self.model(X_batch)
                predictions.extend(preds.cpu().numpy())
        
        return np.array(predictions)
    
    def cleanup(self):
        """Clean up GPU memory."""
        if torch.cuda.is_available():
            del self.model
            torch.cuda.empty_cache()
            gc.collect()


# ==================== ENSEMBLE ====================

class EnsembleModel:
    """Ensemble of MERF + XGBoost + CNN with regularized meta-learner."""
    
    def __init__(self, merf_model, xgb_model, cnn_model, method='ridge'):
        self.merf = merf_model
        self.xgb = xgb_model
        self.cnn = cnn_model
        self.method = method
        self.meta_model = None
    
    def fit_meta_model(self, merf_preds, xgb_preds, cnn_preds, y_true):
        """Learn optimal weights for ensemble with regularization."""
        stacked_preds = np.column_stack([merf_preds, xgb_preds, cnn_preds])
        
        if self.method == 'ridge':
            self.meta_model = Ridge(alpha=2.0, positive=True)  # Increased alpha
        elif self.method == 'lasso':
            self.meta_model = Lasso(alpha=0.2, positive=True)  # Increased alpha
        else:
            self.meta_model = None
            return
        
        self.meta_model.fit(stacked_preds, y_true)
        
        weights = self.meta_model.coef_
        weights = weights / weights.sum()
        
        logging.info(f"  Ensemble weights: MERF={weights[0]:.3f}, "
                    f"XGBoost={weights[1]:.3f}, CNN={weights[2]:.3f}")
    
    def predict(self, X_guide, X_gene, clusters, combined_features):
        """Make ensemble prediction."""
        merf_preds = self.merf.predict(X_guide, X_gene, clusters)
        xgb_preds = self.xgb.predict(combined_features)
        cnn_preds = self.cnn.predict(combined_features)
        
        stacked_preds = np.column_stack([merf_preds, xgb_preds, cnn_preds])
        
        if self.meta_model is not None:
            return self.meta_model.predict(stacked_preds)
        else:
            return (merf_preds + xgb_preds + cnn_preds) / 3


# ==================== EVALUATION ====================

def evaluate_model(predictions, actuals, clusters, dataset_labels, model_name="Model"):
    """Evaluate model performance with per-gene and per-dataset metrics."""
    mse = mean_squared_error(actuals, predictions)
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(actuals, predictions)
    spearman = spearmanr(actuals, predictions)[0]
    pearson = pearsonr(actuals, predictions)[0]
    
    # Per-gene Spearman (median across genes)
    gene_spearmans = []
    for cluster in set(clusters):
        mask = clusters == cluster
        if sum(mask) >= 3:
            try:
                sr = spearmanr(actuals[mask], predictions[mask])[0]
                if not np.isnan(sr):
                    gene_spearmans.append(sr)
            except:
                pass
    
    gene_spearman_median = np.median(gene_spearmans) if gene_spearmans else 0.0
    gene_spearman_mean = np.mean(gene_spearmans) if gene_spearmans else 0.0
    
    # Per-dataset Spearman
    dataset_spearmans = {}
    for dataset in set(dataset_labels):
        mask = dataset_labels == dataset
        if sum(mask) > 0:
            try:
                sr = spearmanr(actuals[mask], predictions[mask])[0]
                dataset_spearmans[f'dataset_{int(dataset)}'] = sr
            except:
                dataset_spearmans[f'dataset_{int(dataset)}'] = 0.0
    
    results = {
        'model': model_name,
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'spearman': spearman,
        'pearson': pearson,
        'gene_spearman_median': gene_spearman_median,
        'gene_spearman_mean': gene_spearman_mean,
        'n_genes_evaluated': len(gene_spearmans)
    }
    results.update(dataset_spearmans)
    
    logging.info(f"\n{model_name} Performance:")
    logging.info(f"  Overall Spearman: {spearman:.4f}")
    logging.info(f"  Gene-level Spearman (median/mean): {gene_spearman_median:.4f} / {gene_spearman_mean:.4f}")
    logging.info(f"  RMSE: {rmse:.4f}, R²: {r2:.4f}")
    for k, v in dataset_spearmans.items():
        logging.info(f"  {k} Spearman: {v:.4f}")
    
    return results


# ==================== VISUALIZATION ====================

def plot_merf_diagnostics(merf_model, train_df, X_guide_train, X_gene_train, 
                          clusters_train, y_train, gene_features, output_dir, prefix='train'):
    """Create MERF-specific diagnostic plots."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get predictions
    y_pred = merf_model.predict(X_guide_train, X_gene_train, clusters_train)
    y_pred_full = merf_model.predict_full(X_guide_train, X_gene_train, clusters_train)
    
    # Get random effects
    random_effects_coef = merf_model.get_random_effects()
    
    if random_effects_coef is None or len(random_effects_coef) == 0:
        logging.warning("No random effects available, skipping MERF diagnostics")
        return
    
    if not isinstance(random_effects_coef, pd.DataFrame):
        random_effects_coef = pd.DataFrame(random_effects_coef)
    
    if random_effects_coef.shape[1] == len(gene_features):
        random_effects_coef.columns = gene_features
    
    # Clean train_df
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    essential_cols = ['clusters', 'dataset', 'median']
    cols_to_keep = list(set(numeric_cols + essential_cols) & set(train_df.columns))
    train_df_clean = train_df[cols_to_keep].copy()
    
    # 1. Random effect coefficients boxplot
    plot_data = defaultdict(list)
    for idx in range(len(random_effects_coef)):
        for col_idx, feature in enumerate(gene_features):
            if col_idx < random_effects_coef.shape[1]:
                plot_data['value'].append(random_effects_coef.iloc[idx, col_idx])
                plot_data['feature'].append(feature)
    
    plt.figure(figsize=(8, 6))
    if len(plot_data['value']) > 0:
        sns.boxplot(data=plot_data, x='value', y='feature', orient='h', 
                    showfliers=False, palette='Blues')
        plt.xlabel("Coefficient")
        plt.title("Random Effect Model Coefficients")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{prefix}_merf_random_coef.png'), dpi=400)
    plt.close()
    
    # 2. Feature effects
    train_re = train_df_clean.groupby("clusters").mean(numeric_only=True)
    common_genes = train_re.index.intersection(random_effects_coef.index)
    
    if len(common_genes) == 0:
        logging.warning("No common genes between train data and random effects")
        return
    
    train_re = train_re.loc[common_genes]
    random_effects_coef_aligned = random_effects_coef.loc[common_genes]
    
    numeric_gene_features = [f for f in gene_features if 'dataset' not in f]
    categorical_gene_features = [f for f in gene_features if 'dataset' in f]
    
    if len(numeric_gene_features) > 0 and all(f in train_re.columns for f in numeric_gene_features):
        scaler = StandardScaler()
        Z_scaled_numeric = scaler.fit_transform(train_re[numeric_gene_features])
        if len(categorical_gene_features) > 0 and all(f in train_re.columns for f in categorical_gene_features):
            Z_scaled = np.c_[Z_scaled_numeric, train_re[categorical_gene_features].values]
        else:
            Z_scaled = Z_scaled_numeric
    elif len(categorical_gene_features) > 0 and all(f in train_re.columns for f in categorical_gene_features):
        Z_scaled = train_re[categorical_gene_features].values
    else:
        logging.warning("Required gene features not found")
        return
    
    effects = pd.DataFrame(
        data=random_effects_coef_aligned.values * Z_scaled, 
        columns=gene_features, 
        index=random_effects_coef_aligned.index
    )
    
    plot_data = defaultdict(list)
    for idx in range(len(effects)):
        for col_idx, feature in enumerate(gene_features):
            plot_data['value'].append(effects.iloc[idx, col_idx])
            plot_data['feature'].append(feature)
    
    plt.figure(figsize=(8, 6))
    if len(plot_data['value']) > 0:
        sns.boxplot(data=plot_data, x='value', y='feature', orient='h',
                    showfliers=False, palette='Blues')
        plt.xlabel("Feature Effects")
        plt.title("Random Effect Feature Contributions")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{prefix}_merf_feature_effects.png'), dpi=400)
    plt.close()
    
    # 3. Scatter: median log2FC vs predicted random effects
    train_df_clean = train_df_clean.copy()
    train_df_clean['gene_pred'] = 0.0
    gene_preds = np.sum(effects.values, axis=1)
    
    for i, gene_id in enumerate(effects.index):
        mask = train_df_clean['clusters'] == gene_id
        train_df_clean.loc[mask, 'gene_pred'] = gene_preds[i]
    
    median_by_gene = train_df_clean.groupby(['clusters', 'dataset']).agg({
        'median': 'first',
        'gene_pred': 'first'
    }).reset_index()
    
    plt.figure(figsize=(8, 6))
    dataset_labels = ['E75 Rousset', 'E18 Cui', 'Wang']
    for dataset in median_by_gene['dataset'].unique():
        data = median_by_gene[median_by_gene['dataset'] == dataset]
        if len(data) > 2:
            try:
                sr = spearmanr(data['median'], data['gene_pred'])[0]
                plt.scatter(data['median'], data['gene_pred'], 
                           label=f'{dataset_labels[int(dataset)]} (ρ={sr:.3f})',
                           alpha=0.6, s=50)
            except:
                plt.scatter(data['median'], data['gene_pred'], 
                           label=f'{dataset_labels[int(dataset)]}',
                           alpha=0.6, s=50)
    
    plt.xlabel("Median log2FC of gRNAs per Gene")
    plt.ylabel("Predicted Random Effects")
    plt.title("Random Effect Model: Gene-Level Predictions")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_merf_gene_level.png'), dpi=400)
    plt.close()
    
    # 4. Scatter: residual vs fixed effect predictions
    y_train_array = y_train if isinstance(y_train, np.ndarray) else y_train.values
    train_df_clean['residual'] = y_train_array - train_df_clean['gene_pred'].values
    
    # Create array position mapping
    train_df_clean = train_df_clean.reset_index(drop=True)
    
    plt.figure(figsize=(8, 6))
    for dataset in train_df_clean['dataset'].unique():
        data_mask = train_df_clean['dataset'] == dataset
        data = train_df_clean[data_mask]
        if len(data) > 2:
            try:
                sr = spearmanr(data['residual'], y_pred[data.index])[0]
                plt.scatter(data['residual'], y_pred[data.index],
                           label=f'{dataset_labels[int(dataset)]} (ρ={sr:.3f})',
                           alpha=0.4, s=20)
            except:
                plt.scatter(data['residual'], y_pred[data.index],
                           label=f'{dataset_labels[int(dataset)]}',
                           alpha=0.4, s=20)
    
    plt.xlabel("Residual log2FC (Observed - Random Effect)")
    plt.ylabel("Predicted Fixed Effects")
    plt.title("Fixed Effect Model Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_merf_fixed_effects.png'), dpi=400)
    plt.close()
    
    # 5. Full MERF predictions
    plt.figure(figsize=(8, 6))
    for dataset in train_df_clean['dataset'].unique():
        data_mask = train_df_clean['dataset'] == dataset
        data = train_df_clean[data_mask]
        data_y = y_train_array[data.index]
        data_pred = y_pred_full[data.index]
        if len(data_y) > 2:
            try:
                sr = spearmanr(data_y, data_pred)[0]
                plt.scatter(data_y, data_pred,
                            label=f'{dataset_labels[int(dataset)]} (ρ={sr:.3f})',
                            alpha=0.4, s=20)
            except:
                plt.scatter(data_y, data_pred,
                           label=f'{dataset_labels[int(dataset)]}',
                           alpha=0.4, s=20)
    
    plt.plot([y_train_array.min(), y_train_array.max()],
            [y_train_array.min(), y_train_array.max()],
            'r--', lw=2)
    plt.xlabel("Measured log2FC")
    plt.ylabel("MERF Predictions (Fixed + Random)")
    plt.title(f"Full MERF Model Performance ({prefix})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_merf_full_predictions.png'), dpi=400)
    plt.close()
    
    logging.info(f"MERF diagnostic plots saved to {output_dir}")


def plot_predictions_scatter(predictions, actuals, clusters, datasets, 
                            model_name, output_dir, prefix='test'):
    """Create scatter plot for a single model."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 7))
    dataset_labels = ['E75 Rousset', 'E18 Cui', 'Wang']
    
    for dataset in np.unique(datasets):
        mask = datasets == dataset
        plt.scatter(actuals[mask], predictions[mask], 
                   label=dataset_labels[int(dataset)],
                   alpha=0.4, s=15)
    
    min_val = min(actuals.min(), predictions.min())
    max_val = max(actuals.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    spearman = spearmanr(actuals, predictions)[0]
    r2 = r2_score(actuals, predictions)
    
    plt.xlabel('Measured log2FC', fontsize=12)
    plt.ylabel('Predicted log2FC', fontsize=12)
    plt.title(f'{model_name} ({prefix})\nSpearman: {spearman:.4f}, R²: {r2:.4f}', 
             fontsize=13, fontweight='bold')
    plt.legend(fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_{model_name.lower()}_scatter.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()


def plot_ensemble_results(all_predictions, output_dir, prefix='test'):
    """Create comprehensive visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    actuals = np.array(all_predictions['actual'])
    clusters = np.array(all_predictions['clusters'])
    datasets = np.array(all_predictions['datasets'])
    
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    titles = ['MERF', 'XGBoost', 'CNN', 'Ensemble']
    dataset_labels = ['E75 Rousset', 'E18 Cui', 'Wang']
    
    # 1. Main scatter plots - 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    for idx, (model, title) in enumerate(zip(models, titles)):
        ax = axes[idx // 2, idx % 2]
        preds = np.array(all_predictions[model])
        
        for dataset in np.unique(datasets):
            mask = datasets == dataset
            ax.scatter(actuals[mask], preds[mask], 
                      label=dataset_labels[int(dataset)],
                      alpha=0.4, s=15)
        
        min_val = min(actuals.min(), preds.min())
        max_val = max(actuals.max(), preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        spearman = spearmanr(actuals, preds)[0]
        r2 = r2_score(actuals, preds)
        
        ax.set_xlabel('Measured log2FC', fontsize=12)
        ax.set_ylabel('Predicted log2FC', fontsize=12)
        ax.set_title(f'{title}\nSpearman: {spearman:.4f}, R²: {r2:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_predictions_grid.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    # 2. Per-gene performance comparison
    unique_clusters = np.unique(clusters)
    gene_performance = {model: [] for model in models}
    
    for cluster in unique_clusters:
        mask = clusters == cluster
        if sum(mask) >= 3:
            for model in models:
                try:
                    sr = spearmanr(actuals[mask], 
                                 np.array(all_predictions[model])[mask])[0]
                    if not np.isnan(sr):
                        gene_performance[model].append(sr)
                except:
                    pass
    
    fig, ax = plt.subplots(figsize=(12, 7))
    data_to_plot = [gene_performance[model] for model in models]
    bp = ax.boxplot(data_to_plot, labels=titles, patch_artist=True)
    
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Per-Gene Spearman Correlation', fontsize=13)
    ax.set_title(f'Model Performance Distribution Across Genes ({prefix})', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, model in enumerate(models):
        median = np.median(gene_performance[model])
        mean = np.mean(gene_performance[model])
        ax.text(i + 1, median + 0.02, 
               f'Med: {median:.3f}\nMean: {mean:.3f}', 
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_per_gene_performance.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    # 3. Per-dataset performance
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for dataset_idx, dataset_name in enumerate(dataset_labels):
        ax = axes[dataset_idx]
        mask = datasets == dataset_idx
        
        if sum(mask) == 0:
            continue
        
        dataset_performance = []
        for model in models:
            preds = np.array(all_predictions[model])[mask]
            sr = spearmanr(actuals[mask], preds)[0]
            dataset_performance.append(sr)
        
        bars = ax.bar(titles, dataset_performance, 
                     color=['lightblue', 'lightgreen', 'lightyellow', 'lightcoral'])
        ax.set_ylabel('Spearman Correlation', fontsize=12)
        ax.set_title(f'{dataset_name} ({prefix})', fontsize=13, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, dataset_performance):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_per_dataset_performance.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    logging.info(f"All {prefix} plots saved to {output_dir}")


# ==================== TRAINING & EVALUATION ====================

def run_cross_validation(df, X_guide, X_gene, y, gene_features, guide_features, 
                        guideids, clusters, medians, dataset_col, args):
    """Run k-fold cross-validation with ensemble."""
    
    unique_genes = np.unique(clusters)
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    
    cv_results = []
    all_train_predictions = defaultdict(list)
    all_test_predictions = defaultdict(list)
    
    combined_feature_names = list(guide_features) + list(gene_features)
    
    for fold, (train_gene_idx, val_gene_idx) in enumerate(kf.split(unique_genes)):
        logging.info(f"\n{'='*70}")
        logging.info(f"Fold {fold + 1}/{args.folds}")
        logging.info(f"{'='*70}")
        
        train_genes = unique_genes[train_gene_idx]
        val_genes = unique_genes[val_gene_idx]
        
        train_mask = np.isin(clusters, train_genes)
        val_mask = np.isin(clusters, val_genes)
        
        X_guide_train = X_guide[train_mask].reset_index(drop=True)
        X_guide_val = X_guide[val_mask].reset_index(drop=True)
        X_gene_train = X_gene[train_mask].reset_index(drop=True)
        X_gene_val = X_gene[val_mask].reset_index(drop=True)
        y_train = y[train_mask]
        y_val = y[val_mask]
        clusters_train = pd.Series(clusters[train_mask], index=X_guide_train.index)
        clusters_val = pd.Series(clusters[val_mask], index=X_guide_val.index)
        dataset_train = dataset_col[train_mask]
        dataset_val = dataset_col[val_mask]
        
        train_df = df[train_mask].reset_index(drop=True).copy()
        train_df['dataset'] = dataset_train
        
        X_combined_train = pd.concat([X_guide_train, X_gene_train], axis=1)
        X_combined_val = pd.concat([X_guide_val, X_gene_val], axis=1)
        
        logging.info(f"Train: {len(y_train)} samples, {len(train_genes)} genes")
        logging.info(f"Val: {len(y_val)} samples, {len(val_genes)} genes")
        
        # Create fold-specific output directories
        fold_train_dir = os.path.join(args.output, 'train_graphs', f'fold_{fold+1}')
        fold_test_dir = os.path.join(args.output, 'test_graphs', f'fold_{fold+1}')
        os.makedirs(fold_train_dir, exist_ok=True)
        os.makedirs(fold_test_dir, exist_ok=True)
        
        # Train MERF
        logging.info("\n[1/3] Training MERF...")
        merf = MERFModel(n_estimators=args.merf_trees, 
                        max_iterations=args.merf_iterations)
        merf.fit(X_guide_train, X_gene_train, clusters_train, y_train, gene_features)
        
        merf_preds_train = merf.predict(X_guide_train, X_gene_train, clusters_train)
        merf_preds_val = merf.predict(X_guide_val, X_gene_val, clusters_val)
        
        merf_train_results = evaluate_model(merf_preds_train, y_train, clusters_train, 
                                           dataset_train, "MERF (Train)")
        merf_results = evaluate_model(merf_preds_val, y_val, clusters_val, 
                                     dataset_val, "MERF (Test)")
        
        # MERF diagnostics for each fold
        plot_merf_diagnostics(merf, train_df, X_guide_train, X_gene_train,
                            clusters_train, y_train, gene_features, 
                            fold_train_dir, prefix='train')
        
        plot_predictions_scatter(merf_preds_train, y_train, clusters_train, dataset_train,
                               'MERF', fold_train_dir, prefix='train')
        plot_predictions_scatter(merf_preds_val, y_val, clusters_val, dataset_val,
                               'MERF', fold_test_dir, prefix='test')
        
        # Train XGBoost
        logging.info("\n[2/3] Training XGBoost...")
        xgb_model = XGBoostModel()
        xgb_model.fit(X_combined_train, y_train, X_combined_val, y_val)
        
        xgb_preds_train = xgb_model.predict(X_combined_train)
        xgb_preds_val = xgb_model.predict(X_combined_val)
        
        xgb_train_results = evaluate_model(xgb_preds_train, y_train, clusters_train,
                                          dataset_train, "XGBoost (Train)")
        xgb_results = evaluate_model(xgb_preds_val, y_val, clusters_val,
                                    dataset_val, "XGBoost (Test)")
        
        plot_predictions_scatter(xgb_preds_train, y_train, clusters_train, dataset_train,
                               'XGBoost', fold_train_dir, prefix='train')
        plot_predictions_scatter(xgb_preds_val, y_val, clusters_val, dataset_val,
                               'XGBoost', fold_test_dir, prefix='test')
        
        # Train CNN
        logging.info("\n[3/3] Training CNN...")
        cnn = CNNModel(input_dim=X_combined_train.shape[1], 
                      hidden_dim=args.cnn_hidden,
                      dropout=args.cnn_dropout, lr=args.cnn_lr, 
                      epochs=args.cnn_epochs, batch_size=args.cnn_batch_size)
        cnn.fit(X_combined_train.values, y_train, X_combined_val.values, y_val)
        
        cnn_preds_train = cnn.predict(X_combined_train.values)
        cnn_preds_val = cnn.predict(X_combined_val.values)
        
        cnn_train_results = evaluate_model(cnn_preds_train, y_train, clusters_train,
                                          dataset_train, "CNN (Train)")
        cnn_results = evaluate_model(cnn_preds_val, y_val, clusters_val,
                                    dataset_val, "CNN (Test)")
        
        plot_predictions_scatter(cnn_preds_train, y_train, clusters_train, dataset_train,
                               'CNN', fold_train_dir, prefix='train')
        plot_predictions_scatter(cnn_preds_val, y_val, clusters_val, dataset_val,
                               'CNN', fold_test_dir, prefix='test')
        
        # Ensemble
        logging.info("\n[Ensemble] Combining models...")
        ensemble = EnsembleModel(merf, xgb_model, cnn, method=args.ensemble_method)
        ensemble.fit_meta_model(merf_preds_train, xgb_preds_train, 
                               cnn_preds_train, y_train)
        
        ensemble_preds_train = ensemble.predict(X_guide_train, X_gene_train, 
                                               clusters_train, X_combined_train)
        ensemble_preds_val = ensemble.predict(X_guide_val, X_gene_val, 
                                             clusters_val, X_combined_val)
        
        ensemble_train_results = evaluate_model(ensemble_preds_train, y_train, 
                                               clusters_train, dataset_train, 
                                               "Ensemble (Train)")
        ensemble_results = evaluate_model(ensemble_preds_val, y_val, clusters_val,
                                         dataset_val, "Ensemble (Test)")
        
        plot_predictions_scatter(ensemble_preds_train, y_train, clusters_train, dataset_train,
                               'Ensemble', fold_train_dir, prefix='train')
        plot_predictions_scatter(ensemble_preds_val, y_val, clusters_val, dataset_val,
                               'Ensemble', fold_test_dir, prefix='test')
        
        # Store fold results
        cv_results.append({
            'fold': fold,
            'merf_train': merf_train_results,
            'merf': merf_results,
            'xgboost_train': xgb_train_results,
            'xgboost': xgb_results,
            'cnn_train': cnn_train_results,
            'cnn': cnn_results,
            'ensemble_train': ensemble_train_results,
            'ensemble': ensemble_results
        })
        
        # Collect train predictions
        all_train_predictions['merf'].extend(merf_preds_train)
        all_train_predictions['xgboost'].extend(xgb_preds_train)
        all_train_predictions['cnn'].extend(cnn_preds_train)
        all_train_predictions['ensemble'].extend(ensemble_preds_train)
        all_train_predictions['actual'].extend(y_train)
        all_train_predictions['clusters'].extend(clusters_train)
        all_train_predictions['datasets'].extend(dataset_train)
        
        # Collect test predictions
        all_test_predictions['merf'].extend(merf_preds_val)
        all_test_predictions['xgboost'].extend(xgb_preds_val)
        all_test_predictions['cnn'].extend(cnn_preds_val)
        all_test_predictions['ensemble'].extend(ensemble_preds_val)
        all_test_predictions['actual'].extend(y_val)
        all_test_predictions['clusters'].extend(clusters_val)
        all_test_predictions['datasets'].extend(dataset_val)
        
        # Store feature importance from first fold
        if fold == 0:
            # Store correct feature importances
            all_train_predictions['merf_importance'] = merf.get_feature_importance()
            all_train_predictions['xgb_importance'] = xgb_model.get_feature_importance()
            all_train_predictions['merf_feature_names'] = list(X_guide_train.columns)
            all_train_predictions['xgb_feature_names'] = combined_feature_names
        
        # Create fold summary plots
        fold_train_preds = {
            'merf': merf_preds_train,
            'xgboost': xgb_preds_train,
            'cnn': cnn_preds_train,
            'ensemble': ensemble_preds_train,
            'actual': y_train,
            'clusters': clusters_train,
            'datasets': dataset_train
        }
        
        fold_test_preds = {
            'merf': merf_preds_val,
            'xgboost': xgb_preds_val,
            'cnn': cnn_preds_val,
            'ensemble': ensemble_preds_val,
            'actual': y_val,
            'clusters': clusters_val,
            'datasets': dataset_val
        }
        
        plot_ensemble_results(fold_train_preds, fold_train_dir, prefix='train')
        plot_ensemble_results(fold_test_preds, fold_test_dir, prefix='test')
        
        # Save checkpoint
        checkpoint = {
            'fold': fold,
            'merf_model': merf,
            'xgb_model': xgb_model,
            'ensemble': ensemble,
            'results': cv_results[-1]
        }
        checkpoint_path = os.path.join(args.output, f'checkpoint_fold_{fold+1}.pkl')
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        logging.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Clean up CNN to free memory
        cnn.cleanup()
        del cnn
        gc.collect()
    
    # Copy first fold feature importances to test predictions
    all_test_predictions['merf_importance'] = all_train_predictions.get('merf_importance')
    all_test_predictions['xgb_importance'] = all_train_predictions.get('xgb_importance')
    all_test_predictions['merf_feature_names'] = all_train_predictions.get('merf_feature_names')
    all_test_predictions['xgb_feature_names'] = all_train_predictions.get('xgb_feature_names')
    
    return cv_results, all_train_predictions, all_test_predictions


# ==================== RESULTS SAVING ====================

def save_results(cv_results, all_train_preds, all_test_preds, output_dir):
    """Save results to files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Summary statistics for both train and test
    summary = []
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    
    for model in models:
        # Test performance
        test_spearmans = [fold[model]['spearman'] for fold in cv_results]
        test_gene_spearmans_median = [fold[model]['gene_spearman_median'] for fold in cv_results]
        test_r2s = [fold[model]['r2'] for fold in cv_results]
        test_rmses = [fold[model]['rmse'] for fold in cv_results]
        
        # Train performance
        train_spearmans = [fold[f'{model}_train']['spearman'] for fold in cv_results]
        train_gene_spearmans_median = [fold[f'{model}_train']['gene_spearman_median'] for fold in cv_results]
        train_r2s = [fold[f'{model}_train']['r2'] for fold in cv_results]
        
        summary.append({
            'Model': model.upper(),
            'Test_Spearman_Mean': np.mean(test_spearmans),
            'Test_Spearman_Std': np.std(test_spearmans),
            'Train_Spearman_Mean': np.mean(train_spearmans),
            'Train_Spearman_Std': np.std(train_spearmans),
            'Overfit_Gap': np.mean(train_spearmans) - np.mean(test_spearmans),
            'Test_Gene_Spearman_Mean': np.mean(test_gene_spearmans_median),
            'Test_Gene_Spearman_Std': np.std(test_gene_spearmans_median),
            'Train_Gene_Spearman_Mean': np.mean(train_gene_spearmans_median),
            'Test_R2_Mean': np.mean(test_r2s),
            'Train_R2_Mean': np.mean(train_r2s),
            'Test_RMSE_Mean': np.mean(test_rmses)
        })
    
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(output_dir, 'ensemble_summary.csv'), index=False)
    
    logging.info("\n" + "="*70)
    logging.info("FINAL CROSS-VALIDATION RESULTS")
    logging.info("="*70)
    print(summary_df.to_string(index=False))
    
    # Detailed fold results
    detailed_results = []
    for fold_data in cv_results:
        fold = fold_data['fold']
        for model in models:
            # Test results
            result = fold_data[model].copy()
            result['fold'] = fold
            result['split'] = 'test'
            detailed_results.append(result)
            
            # Train results
            train_result = fold_data[f'{model}_train'].copy()
            train_result['fold'] = fold
            train_result['split'] = 'train'
            detailed_results.append(train_result)
    
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_csv(os.path.join(output_dir, 'detailed_fold_results.csv'), index=False)
    
    # Save train predictions
    train_pred_df = pd.DataFrame({
        'actual': all_train_preds['actual'],
        'merf': all_train_preds['merf'],
        'xgboost': all_train_preds['xgboost'],
        'cnn': all_train_preds['cnn'],
        'ensemble': all_train_preds['ensemble'],
        'gene_cluster': all_train_preds['clusters'],
        'dataset': all_train_preds['datasets']
    })
    train_pred_df.to_csv(os.path.join(output_dir, 'train_predictions.csv'), index=False)
    
    # Save test predictions
    test_pred_df = pd.DataFrame({
        'actual': all_test_preds['actual'],
        'merf': all_test_preds['merf'],
        'xgboost': all_test_preds['xgboost'],
        'cnn': all_test_preds['cnn'],
        'ensemble': all_test_preds['ensemble'],
        'gene_cluster': all_test_preds['clusters'],
        'dataset': all_test_preds['datasets']
    })
    test_pred_df.to_csv(os.path.join(output_dir, 'test_predictions.csv'), index=False)
    
    # Per-gene performance analysis (test)
    gene_performance_data = []
    for cluster in test_pred_df['gene_cluster'].unique():
        cluster_data = test_pred_df[test_pred_df['gene_cluster'] == cluster]
        if len(cluster_data) >= 3:
            for model in models:
                try:
                    sr = spearmanr(cluster_data['actual'], cluster_data[model])[0]
                    if not np.isnan(sr):
                        gene_performance_data.append({
                            'gene_cluster': cluster,
                            'model': model,
                            'spearman': sr,
                            'n_guides': len(cluster_data),
                            'dataset': cluster_data['dataset'].iloc[0],
                            'split': 'test'
                        })
                except:
                    pass
    
    gene_perf_df = pd.DataFrame(gene_performance_data)
    gene_perf_df.to_csv(os.path.join(output_dir, 'per_gene_performance.csv'), index=False)
    
    # Feature importance comparison
    if 'merf_importance' in all_test_preds and 'xgb_importance' in all_test_preds:
        merf_feat_names = all_test_preds['merf_feature_names']
        xgb_feat_names = all_test_preds['xgb_feature_names']
        
        merf_importance_df = pd.DataFrame({
            'feature': merf_feat_names,
            'importance': all_test_preds['merf_importance']
        }).sort_values('importance', ascending=False)
        
        xgb_importance_df = pd.DataFrame({
            'feature': xgb_feat_names,
            'importance': all_test_preds['xgb_importance']
        }).sort_values('importance', ascending=False)
        
        merf_importance_df.to_csv(os.path.join(output_dir, 'merf_feature_importance.csv'), index=False)
        xgb_importance_df.to_csv(os.path.join(output_dir, 'xgb_feature_importance.csv'), index=False)
        
        # Combined comparison plot
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        top_merf = merf_importance_df.head(20)
        plt.barh(range(len(top_merf)), top_merf['importance'].values)
        plt.yticks(range(len(top_merf)), top_merf['feature'].values, fontsize=8)
        plt.xlabel('Importance')
        plt.title('MERF Top 20 Features')
        plt.gca().invert_yaxis()
        
        plt.subplot(1, 2, 2)
        top_xgb = xgb_importance_df.head(20)
        plt.barh(range(len(top_xgb)), top_xgb['importance'].values)
        plt.yticks(range(len(top_xgb)), top_xgb['feature'].values, fontsize=8)
        plt.xlabel('Importance')
        plt.title('XGBoost Top 20 Features')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance_top20.png'), 
                    dpi=400, bbox_inches='tight')
        plt.close()
    
    logging.info(f"\nResults saved to {output_dir}")


# ==================== MAIN ====================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Ensemble CRISPRi Guide Prediction (Fixed)')
    
    # Data
    parser.add_argument('--datasets', nargs='+', required=True,
                       help='Paths to dataset CSV files')
    parser.add_argument('-o', '--output', default='results_ensemble_fixed',
                       help='Output directory')
    
    # Cross-validation
    parser.add_argument('--folds', type=int, default=10,
                       help='Number of CV folds (default: 10)')
    
    # MERF parameters (REGULARIZED)
    parser.add_argument('--merf-trees', type=int, default=300,
                       help='Number of trees in MERF (default: 300, reduced for regularization)')
    parser.add_argument('--merf-iterations', type=int, default=10,
                       help='Max EM iterations for MERF (default: 10, reduced for regularization)')
    
    # XGBoost parameters (REGULARIZED)
    parser.add_argument('--xgb-trees', type=int, default=1000,
                       help='Number of trees in XGBoost (default: 1000, with early stopping)')
    parser.add_argument('--xgb-lr', type=float, default=0.03,
                       help='XGBoost learning rate (default: 0.03, reduced for regularization)')
    parser.add_argument('--xgb-depth', type=int, default=5,
                       help='XGBoost max depth (default: 5, reduced for regularization)')
    
    # CNN parameters (REGULARIZED)
    parser.add_argument('--cnn-hidden', type=int, default=64,
                       help='CNN hidden dimension (default: 64)')
    parser.add_argument('--cnn-dropout', type=float, default=0.5,
                       help='CNN dropout rate (default: 0.5, increased for regularization)')
    parser.add_argument('--cnn-lr', type=float, default=0.0005,
                       help='CNN learning rate (default: 0.0005, reduced for regularization)')
    parser.add_argument('--cnn-epochs', type=int, default=100,
                       help='CNN training epochs (default: 100)')
    parser.add_argument('--cnn-batch-size', type=int, default=128,
                       help='CNN batch size (default: 128)')
    
    # Ensemble
    parser.add_argument('--ensemble-method', default='ridge',
                       choices=['ridge', 'lasso', 'average'],
                       help='Ensemble combination method (default: ridge)')
    
    # Miscellaneous
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, 'train_graphs'), exist_ok=True)
    os.makedirs(os.path.join(args.output, 'test_graphs'), exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.output, 'ensemble.log')),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logging.info("="*70)
    logging.info("Ensemble CRISPRi Guide Efficiency Prediction (FIXED)")
    logging.info("="*70)
    logging.info(f"Python script: {sys.argv[0]}")
    logging.info(f"Arguments: {args}")
    logging.info(f"Output directory: {args.output}")
    logging.info(f"Cross-validation folds: {args.folds}")
    logging.info(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    logging.info(f"Random seed: {args.seed}")
    logging.info("\nREGULARIZATION IMPROVEMENTS:")
    logging.info("  - MERF: Limited depth, increased min_samples")
    logging.info("  - XGBoost: Stronger L1/L2, early stopping")
    logging.info("  - CNN: Increased dropout, weight decay")
    logging.info("  - Ensemble: Stronger meta-model regularization")
    
    # Load and combine datasets
    logging.info("\n" + "="*70)
    logging.info("Loading datasets...")
    logging.info("="*70)
    
    dfs = []
    dataset_names = []
    
    for i, filepath in enumerate(args.datasets):
        try:
            df = pd.read_csv(filepath, sep='\t')
            if len(df.columns) == 1:
                df = pd.read_csv(filepath)
        except:
            df = pd.read_csv(filepath)
        
        df['dataset'] = i
        dfs.append(df)
        
        dataset_name = os.path.basename(filepath).replace('.csv', '')
        dataset_names.append(dataset_name)
        
        logging.info(f"  Dataset {i} ({dataset_name}): {len(df)} samples")
    
    combined_df = pd.concat(dfs, ignore_index=True)
    logging.info(f"\nCombined dataset: {len(combined_df)} samples from "
                f"{len(dataset_names)} datasets")
    
    # Save dataset mapping
    with open(os.path.join(args.output, 'dataset_mapping.txt'), 'w') as f:
        for i, name in enumerate(dataset_names):
            f.write(f"Dataset {i}: {name}\n")
    
    # Process data
    logging.info("\n" + "="*70)
    logging.info("Feature Engineering & Data Processing")
    logging.info("="*70)
    
    X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col, processed_df = process_dataframe(combined_df)
    
    logging.info(f"\nFinal processed dataset:")
    logging.info(f"  Samples: {len(y)}")
    logging.info(f"  Genes: {len(np.unique(clusters))}")
    logging.info(f"  Guide features: {len(guide_features)}")
    logging.info(f"  Gene features: {len(gene_features)}")
    
    # Save feature lists
    with open(os.path.join(args.output, 'feature_lists.txt'), 'w') as f:
        f.write("GENE FEATURES (Random Effects):\n")
        f.write("=" * 50 + "\n")
        for feat in gene_features:
            f.write(f"  {feat}\n")
        f.write("\n\nGUIDE FEATURES (Fixed Effects):\n")
        f.write("=" * 50 + "\n")
        for feat in guide_features[:50]:
            f.write(f"  {feat}\n")
        if len(guide_features) > 50:
            f.write(f"  ... and {len(guide_features) - 50} more\n")
    
    # Run cross-validation
    logging.info("\n" + "="*70)
    logging.info("Starting Cross-Validation")
    logging.info("="*70)
    
    start_time = time.time()
    
    cv_results, all_train_preds, all_test_preds = run_cross_validation(
        processed_df, X_guide, X_gene, y, gene_features, guide_features,
        guideids, clusters, medians, dataset_col, args
    )
    
    elapsed = time.time() - start_time
    logging.info(f"\nTotal CV time: {elapsed/60:.2f} minutes")
    
    # Save results
    logging.info("\n" + "="*70)
    logging.info("Saving Results")
    logging.info("="*70)
    
    save_results(cv_results, all_train_preds, all_test_preds, args.output)
    
    # Create aggregated plots
    logging.info("\n" + "="*70)
    logging.info("Creating Aggregated Visualizations")
    logging.info("="*70)
    
    train_graphs_dir = os.path.join(args.output, 'train_graphs')
    test_graphs_dir = os.path.join(args.output, 'test_graphs')
    
    plot_ensemble_results(all_train_preds, train_graphs_dir, prefix='train_all')
    plot_ensemble_results(all_test_preds, test_graphs_dir, prefix='test_all')
    
    # Final summary
    logging.info("\n" + "="*70)
    logging.info("ENSEMBLE TRAINING COMPLETE")
    logging.info("="*70)
    logging.info(f"Total execution time: {(time.time() - start_time)/60:.2f} minutes")
    logging.info(f"All results saved to: {args.output}")
    logging.info(f"  - Train graphs: {train_graphs_dir}")
    logging.info(f"  - Test graphs: {test_graphs_dir}")
    
    # Print key results with overfitting analysis
    logging.info("\n" + "="*70)
    logging.info("KEY PERFORMANCE METRICS (with Overfitting Analysis)")
    logging.info("="*70)
    
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    for model in models:
        train_spearmans = [fold[f'{model}_train']['spearman'] for fold in cv_results]
        test_spearmans = [fold[model]['spearman'] for fold in cv_results]
        train_gene_spearmans = [fold[f'{model}_train']['gene_spearman_median'] for fold in cv_results]
        test_gene_spearmans = [fold[model]['gene_spearman_median'] for fold in cv_results]
        
        overfit_gap = np.mean(train_spearmans) - np.mean(test_spearmans)
        
        logging.info(f"\n{model.upper()}:")
        logging.info(f"  Train Spearman: {np.mean(train_spearmans):.4f} ± {np.std(train_spearmans):.4f}")
        logging.info(f"  Test Spearman:  {np.mean(test_spearmans):.4f} ± {np.std(test_spearmans):.4f}")
        logging.info(f"  Overfit Gap:    {overfit_gap:.4f} {'⚠️ HIGH' if overfit_gap > 0.10 else '✓ Good'}")
        logging.info(f"  Test Gene-level: {np.mean(test_gene_spearmans):.4f} ± {np.std(test_gene_spearmans):.4f}")
    
    logging.info("\n" + "="*70)
    logging.info("Analysis complete!")
    logging.info("="*70)


if __name__ == '__main__':
    main()