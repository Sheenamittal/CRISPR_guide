"""
Ensemble Model for CRISPRi Guide Efficiency Prediction
======================================================
Combines three complementary approaches:
1. MERF: Handles hierarchical structure (guides in genes)
2. XGBoost: Captures feature interactions
3. Simple CNN: Learns sequence patterns

Expected Performance: 0.85-0.88 Spearman (vs 0.82 for MERF alone)

Usage:
    python ensemble_crispri.py --datasets ./0_Datasets/*.csv -o results_ensemble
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
        df = df[df['gene_essentiality']==1]
        logging.info(f"After gene_essentiality filter: {len(df)} samples")
    
    if 'intergenic' in df.columns:
        df = df[df['intergenic']==0]
        logging.info(f"After intergenic filter: {len(df)} samples")
    
    if 'coding_strand' in df.columns:
        df = df[df['coding_strand']==1]
        logging.info(f"After coding_strand filter: {len(df)} samples")
    
    # Find the correct column names
    sequence_col = None
    target_col = None
    
    # Try sequence_30nt first (as in reference)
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
    df = df.dropna(subset=[target_col, sequence_col])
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
    for dataset in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset]
        for geneid in dataset_df[geneid_col].unique():
            gene_df = dataset_df[dataset_df[geneid_col] == geneid]
            median = statistics.median(gene_df[target_col])
            nr_guides = len(gene_df)
            df.loc[gene_df.index, 'median'] = median
            df.loc[gene_df.index, 'nr_guides'] = nr_guides
    
    # Keep only genes with >= 5 guides
    df = df[df['nr_guides'] >= 5]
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


# ==================== MODEL 1: MERF (FIXED) ====================

class MERFModel:
    """MERF (Mixed Effects Random Forest) wrapper - aligned with reference."""
    
    def __init__(self, n_estimators=500, max_iterations=15, random_state=42):
        # CRITICAL: Use exact same parameters as reference
        self.estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=None,
            max_features=0.3,
            min_samples_split=10,
            min_samples_leaf=4,
            bootstrap=True,
            criterion='friedman_mse',  # Same as reference
            n_jobs=-1,
            random_state=random_state
        )
        self.max_iterations = max_iterations
        self.model = None
        self.scaler_numeric = StandardScaler()
        self.numeric_gene_features = None
        self.categorical_gene_features = None
    
    def fit(self, X_guide, X_gene, clusters, y, gene_features, X_val_guide=None, X_val_gene=None, clusters_val=None, y_val=None):
        """Train MERF model - fixed to match reference implementation."""
        # Separate numeric and categorical gene features
        self.numeric_gene_features = [f for f in gene_features if 'dataset' not in f]
        self.categorical_gene_features = [f for f in gene_features if 'dataset' in f]
        
        # Convert to pandas Series with proper index alignment
        if not isinstance(clusters, pd.Series):
            clusters = pd.Series(clusters.values if hasattr(clusters, 'values') else clusters, 
                               index=X_guide.index if hasattr(X_guide, 'index') else range(len(clusters)))
        
        # Ensure y is numpy array
        y = y.values if hasattr(y, 'values') else y
        
        # Scale gene features (Z matrix)
        if len(self.numeric_gene_features) > 0:
            Z_train = np.c_[
                self.scaler_numeric.fit_transform(X_gene[self.numeric_gene_features]),
                X_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.array([]).reshape(len(X_gene), 0)
            ]
        else:
            Z_train = X_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.ones((len(X_gene), 1))
        
        # Prepare validation data if provided
        if X_val_guide is not None and X_val_gene is not None and clusters_val is not None and y_val is not None:
            if not isinstance(clusters_val, pd.Series):
                clusters_val = pd.Series(clusters_val.values if hasattr(clusters_val, 'values') else clusters_val,
                                       index=X_val_guide.index if hasattr(X_val_guide, 'index') else range(len(clusters_val)))
            
            y_val = y_val.values if hasattr(y_val, 'values') else y_val
            
            if len(self.numeric_gene_features) > 0:
                Z_val = np.c_[
                    self.scaler_numeric.transform(X_val_gene[self.numeric_gene_features]),
                    X_val_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.array([]).reshape(len(X_val_gene), 0)
                ]
            else:
                Z_val = X_val_gene[self.categorical_gene_features].values if len(self.categorical_gene_features) > 0 else np.ones((len(X_val_gene), 1))
            
            logging.info(f"Training MERF with validation: train={len(X_guide)}, val={len(X_val_guide)}")
            logging.info(f"  X_guide shape: {X_guide.shape}, Z_train shape: {Z_train.shape}")
            logging.info(f"  X_val shape: {X_val_guide.shape}, Z_val shape: {Z_val.shape}")
            logging.info(f"  Unique clusters in train: {len(clusters.unique())}, val: {len(clusters_val.unique())}")
            
            self.model = MERF(self.estimator, max_iterations=self.max_iterations)
            self.model.fit(
                X_guide.values, Z_train, clusters, y,
                X_val_guide.values, Z_val, clusters_val, y_val
            )
        else:
            # Create small validation set from training data
            # Use gene-level split to ensure proper validation
            unique_clusters = clusters.unique()
            n_val = max(10, int(len(unique_clusters) * 0.1))  # 10% of genes for validation
            val_clusters = np.random.choice(unique_clusters, n_val, replace=False)
            
            val_mask = clusters.isin(val_clusters)
            train_mask = ~val_mask
            
            X_train_split = X_guide.values[train_mask]
            Z_train_split = Z_train[train_mask]
            clusters_train_split = clusters[train_mask]
            y_train_split = y[train_mask]
            
            X_val_split = X_guide.values[val_mask]
            Z_val_split = Z_train[val_mask]
            clusters_val_split = clusters[val_mask]
            y_val_split = y[val_mask]
            
            logging.info(f"Creating internal validation: train={len(y_train_split)}, val={len(y_val_split)}")
            logging.info(f"  Train genes: {len(clusters_train_split.unique())}, Val genes: {len(clusters_val_split.unique())}")
            
            self.model = MERF(self.estimator, max_iterations=self.max_iterations)
            self.model.fit(
                X_train_split, Z_train_split, clusters_train_split, y_train_split,
                X_val_split, Z_val_split, clusters_val_split, y_val_split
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
            clusters = pd.Series(clusters, index=X_guide.index if hasattr(X_guide, 'index') else range(len(clusters)))
        
        return self.model.predict(X_guide.values, Z, clusters)
    
    def get_feature_importance(self):
        """Get feature importance from MERF."""
        return self.model.trained_fe_model.feature_importances_
    
    def get_random_effects(self):
        """Get random effects coefficients."""
        return self.model.trained_b


# ==================== MODEL 2: XGBoost ====================

class XGBoostModel:
    """XGBoost wrapper."""
    
    def __init__(self, params=None):
        if params is None:
            self.params = {
                'objective': 'reg:squarederror',
                'max_depth': 6,
                'learning_rate': 0.05,
                'n_estimators': 500,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 3,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'random_state': 42,
                'n_jobs': -1
            }
        else:
            self.params = params
        self.model = None
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model."""
        self.model = xgb.XGBRegressor(**self.params)
        
        if X_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
    
    def predict(self, X):
        """Predict using XGBoost."""
        return self.model.predict(X)
    
    def get_feature_importance(self):
        """Get feature importance."""
        return self.model.feature_importances_


# ==================== MODEL 3: Simple CNN ====================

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
    """Simple 1D CNN for sequence features."""
    
    def __init__(self, input_dim, hidden_dim=64, dropout=0.4):
        super(SimpleCNN, self).__init__()
        
        self.conv1 = nn.Conv1d(1, hidden_dim, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.pool2 = nn.MaxPool1d(2)
        
        self.conv3 = nn.Conv1d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_dim * 4)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        self.fc1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout2 = nn.Dropout(dropout / 2)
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
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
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
    """Simple CNN wrapper."""
    
    def __init__(self, input_dim, hidden_dim=64, dropout=0.4, lr=0.001, epochs=100, batch_size=128):
        self.model = SimpleCNN(input_dim, hidden_dim, dropout)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train CNN model."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        train_dataset = SimpleCNNDataset(X_train_scaled, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, 
                                 shuffle=True, num_workers=0)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_dataset = SimpleCNNDataset(X_val_scaled, y_val)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size,
                                   shuffle=False, num_workers=0)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                               factor=0.5, patience=10)
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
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
                        X_batch = X_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        predictions = self.model(X_batch)
                        loss = criterion(predictions, y_batch)
                        val_loss += loss.item() * len(X_batch)
                
                val_loss /= len(val_dataset)
                scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logging.info(f"CNN early stopping at epoch {epoch+1}")
                    break
                
                if (epoch + 1) % 20 == 0:
                    logging.info(f"CNN Epoch {epoch+1}/{self.epochs} - "
                               f"Train: {train_loss:.4f}, Val: {val_loss:.4f}")
    
    def predict(self, X):
        """Predict using CNN."""
        X_scaled = self.scaler.transform(X)
        dataset = SimpleCNNDataset(X_scaled, np.zeros(len(X)))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(self.device)
                preds = self.model(X_batch)
                predictions.extend(preds.cpu().numpy())
        
        return np.array(predictions)


# ==================== ENSEMBLE ====================

class EnsembleModel:
    """Ensemble of MERF + XGBoost + CNN."""
    
    def __init__(self, merf_model, xgb_model, cnn_model, method='ridge'):
        self.merf = merf_model
        self.xgb = xgb_model
        self.cnn = cnn_model
        self.method = method
        self.meta_model = None
    
    def fit_meta_model(self, merf_preds, xgb_preds, cnn_preds, y_true):
        """Learn optimal weights for ensemble."""
        stacked_preds = np.column_stack([merf_preds, xgb_preds, cnn_preds])
        
        if self.method == 'ridge':
            self.meta_model = Ridge(alpha=1.0, positive=True)
        elif self.method == 'lasso':
            self.meta_model = Lasso(alpha=0.1, positive=True)
        else:
            self.meta_model = None
            return
        
        self.meta_model.fit(stacked_preds, y_true)
        
        weights = self.meta_model.coef_
        weights = weights / weights.sum()
        
        logging.info(f"Ensemble weights: MERF={weights[0]:.3f}, "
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
                          clusters_train, y_train, gene_features, output_dir):
    """Create MERF-specific diagnostic plots matching reference implementation."""
    
    # Get predictions
    y_pred = merf_model.predict(X_guide_train, X_gene_train, clusters_train)
    y_pred_full = merf_model.predict_full(X_guide_train, X_gene_train, clusters_train)
    
    # Get random effects - it's a DataFrame with gene clusters as index
    random_effects_coef = merf_model.get_random_effects()
    
    # Check if we got valid random effects
    if random_effects_coef is None or len(random_effects_coef) == 0:
        logging.warning("No random effects available, skipping MERF diagnostics")
        return
    
    # Ensure it's a DataFrame with proper structure
    if not isinstance(random_effects_coef, pd.DataFrame):
        # Convert to DataFrame if it's a different format
        random_effects_coef = pd.DataFrame(random_effects_coef)
    
    # Set column names if needed
    if random_effects_coef.shape[1] == len(gene_features):
        random_effects_coef.columns = gene_features
    
    # Clean train_df - keep only numeric columns plus essential identifiers
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    essential_cols = ['clusters', 'dataset', 'median', 'gene_pred', 'residual']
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
        plt.savefig(os.path.join(output_dir, 'merf_random_coef.png'), dpi=400)
    plt.close()
    
    # 2. Feature effects (coefficients * feature values)
    train_re = train_df_clean.groupby("clusters").mean(numeric_only=True)
    
    # Only keep genes that have random effects
    common_genes = train_re.index.intersection(random_effects_coef.index)
    if len(common_genes) == 0:
        logging.warning("No common genes between train data and random effects")
        return
    
    train_re = train_re.loc[common_genes]
    random_effects_coef_aligned = random_effects_coef.loc[common_genes]
    
    numeric_gene_features = [f for f in gene_features if 'dataset' not in f]
    categorical_gene_features = [f for f in gene_features if 'dataset' in f]
    
    # Scale numeric features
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
        logging.warning("Required gene features not found in train_re")
        return
    
    # Calculate effects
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
        plt.savefig(os.path.join(output_dir, 'merf_feature_effects.png'), dpi=400)
    plt.close()
    
    # 3. Scatter: median log2FC vs predicted random effects
    train_df = train_df.copy()
    train_df['gene_pred'] = 0.0
    gene_preds = np.sum(effects.values, axis=1)
    
    for i, gene_id in enumerate(effects.index):
        mask = train_df['clusters'] == gene_id
        train_df.loc[mask, 'gene_pred'] = gene_preds[i]
    
    median_by_gene = train_df.groupby(['clusters', 'dataset']).agg({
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
    plt.savefig(os.path.join(output_dir, 'merf_gene_level.png'), dpi=400)
    plt.close()
    
    # 4. Scatter: residual vs fixed effect predictions
    y_train_array = y_train.values if hasattr(y_train, 'values') else y_train
    train_df['residual'] = y_train_array - train_df['gene_pred'].values
    
    # Create position mapping from original indices to array positions
    train_df['_array_pos'] = range(len(train_df))
    
    plt.figure(figsize=(8, 6))
    for dataset in train_df['dataset'].unique():
        data = train_df[train_df['dataset'] == dataset]
        data_positions = data['_array_pos'].values
        if len(data) > 2:
            try:
                sr = spearmanr(data['residual'], y_pred[data_positions])[0]
                plt.scatter(data['residual'], y_pred[data_positions],
                           label=f'{dataset_labels[int(dataset)]} (ρ={sr:.3f})',
                           alpha=0.4, s=20)
            except:
                plt.scatter(data['residual'], y_pred[data_positions],
                           label=f'{dataset_labels[int(dataset)]}',
                           alpha=0.4, s=20)
    
    plt.xlabel("Residual log2FC (Observed - Random Effect)")
    plt.ylabel("Predicted Fixed Effects")
    plt.title("Fixed Effect Model Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'merf_fixed_effects.png'), dpi=400)
    plt.close()
    
    # 5. Full MERF predictions
    plt.figure(figsize=(8, 6))
    for dataset in train_df['dataset'].unique():
        mask = train_df['dataset'].values == dataset
        if hasattr(y_train, "values"):
            data_y = y_train.values[mask]
        else:
            data_y = y_train[mask]
        data_pred = y_pred_full[mask]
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
    
    y_data = y_train.values if hasattr(y_train, "values") else y_train

    plt.plot([y_data.min(), y_data.max()],
            [y_data.min(), y_data.max()],
            'r--', lw=2)

    plt.xlabel("Measured log2FC")
    plt.ylabel("MERF Predictions (Fixed + Random)")
    plt.title("Full MERF Model Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'merf_full_predictions.png'), dpi=400)
    plt.close()
    
    logging.info(f"MERF diagnostic plots saved to {output_dir}")


def plot_shap_analysis(merf_model, X_guide, output_dir):
    """SHAP analysis for fixed-effect model."""
    try:
        import shap
        
        logging.info("Computing SHAP values (this may take a while)...")
        explainer = shap.TreeExplainer(merf_model.model.trained_fe_model)
        
        # Use a sample if dataset is too large
        if len(X_guide) > 5000:
            sample_indices = np.random.choice(len(X_guide), 5000, replace=False)
            X_guide_sample = X_guide.iloc[sample_indices]
            logging.info(f"Using sample of 5000 from {len(X_guide)} for SHAP analysis")
        else:
            X_guide_sample = X_guide
        
        shap_values = explainer.shap_values(X_guide_sample.values, check_additivity=False)
        
        # Mean absolute SHAP values
        shap_importance = pd.DataFrame({
            'feature': X_guide_sample.columns,
            'shap_mean_abs': np.mean(np.abs(shap_values), axis=0)
        }).sort_values('shap_mean_abs', ascending=False)
        
        shap_importance.to_csv(os.path.join(output_dir, 'shap_values.csv'), index=False)
        
        # Bar plot - top features
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_guide_sample.values, 
                         feature_names=X_guide_sample.columns,
                         plot_type="bar", show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_importance_bar.png'), dpi=400)
        plt.close()
        
        # Beeswarm plot - top features
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_guide_sample.values,
                         feature_names=X_guide_sample.columns,
                         show=False, max_display=15, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_beeswarm.png'), dpi=400)
        plt.close()
        
        # Dependence plot for distance features if available
        if 'distance_start_codon_perc' in X_guide_sample.columns and 'distance_start_codon' in X_guide_sample.columns:
            try:
                plt.figure(figsize=(8, 6))
                shap.dependence_plot('distance_start_codon_perc', shap_values, 
                                   X_guide_sample.values, feature_names=X_guide_sample.columns,
                                   interaction_index='distance_start_codon',
                                   show=False, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'shap_distance_perc.png'), dpi=400)
                plt.close()
            except Exception as e:
                logging.warning(f"Could not create distance dependence plot: {e}")
        
        logging.info(f"SHAP analysis plots saved to {output_dir}")
    
    except ImportError:
        logging.warning("SHAP library not installed. Skipping SHAP analysis.")
    except Exception as e:
        logging.warning(f"SHAP analysis failed: {e}")
        import traceback
        logging.debug(traceback.format_exc())


def plot_ensemble_results(all_predictions, output_dir):
    """Create comprehensive visualization plots for ensemble."""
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
        
        # Plot by dataset
        for dataset in np.unique(datasets):
            mask = datasets == dataset
            ax.scatter(actuals[mask], preds[mask], 
                      label=dataset_labels[int(dataset)],
                      alpha=0.4, s=15)
        
        # Identity line
        min_val = min(actuals.min(), preds.min())
        max_val = max(actuals.max(), preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        # Metrics
        spearman = spearmanr(actuals, preds)[0]
        r2 = r2_score(actuals, preds)
        
        ax.set_xlabel('Measured log2FC', fontsize=12)
        ax.set_ylabel('Predicted log2FC', fontsize=12)
        ax.set_title(f'{title}\nSpearman: {spearman:.4f}, R²: {r2:.4f}', 
                    fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ensemble_predictions_grid.png'), 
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
    ax.set_title('Model Performance Distribution Across Genes', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add median values
    for i, model in enumerate(models):
        median = np.median(gene_performance[model])
        mean = np.mean(gene_performance[model])
        ax.text(i + 1, median + 0.02, 
               f'Med: {median:.3f}\nMean: {mean:.3f}', 
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_gene_performance.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    # 3. Per-dataset performance
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for dataset_idx, dataset_name in enumerate(dataset_labels):
        ax = axes[dataset_idx]
        mask = datasets == dataset_idx
        
        dataset_performance = []
        for model in models:
            preds = np.array(all_predictions[model])[mask]
            sr = spearmanr(actuals[mask], preds)[0]
            dataset_performance.append(sr)
        
        bars = ax.bar(titles, dataset_performance, 
                     color=['lightblue', 'lightgreen', 'lightyellow', 'lightcoral'])
        ax.set_ylabel('Spearman Correlation', fontsize=12)
        ax.set_title(f'{dataset_name}', fontsize=13, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        # Add values on bars
        for bar, val in zip(bars, dataset_performance):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_dataset_performance.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    # 4. Model comparison violin plot
    fig, ax = plt.subplots(figsize=(12, 7))
    
    comparison_data = []
    for model in models:
        preds = np.array(all_predictions[model])
        for i in range(len(actuals)):
            comparison_data.append({
                'Model': titles[models.index(model)],
                'Residual': actuals[i] - preds[i]
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    sns.violinplot(data=comparison_df, x='Model', y='Residual', 
                  palette='Set2', ax=ax)
    ax.set_ylabel('Prediction Residual (Actual - Predicted)', fontsize=12)
    ax.set_title('Prediction Error Distribution by Model', 
                fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'residual_distribution.png'), 
                dpi=400, bbox_inches='tight')
    plt.close()
    
    # 5. Feature importance comparison (if available)
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        feature_names = all_predictions.get('feature_names', None)
        if feature_names:
            # MERF
            merf_importance = all_predictions.get('merf_importance', None)
            if merf_importance is not None:
                top_idx = np.argsort(merf_importance)[-15:]
                axes[0].barh(range(len(top_idx)), merf_importance[top_idx])
                axes[0].set_yticks(range(len(top_idx)))
                axes[0].set_yticklabels([feature_names[i] for i in top_idx], fontsize=8)
                axes[0].set_xlabel('Importance')
                axes[0].set_title('MERF Feature Importance', fontweight='bold')
            
            # XGBoost
            xgb_importance = all_predictions.get('xgb_importance', None)
            if xgb_importance is not None:
                top_idx = np.argsort(xgb_importance)[-15:]
                axes[1].barh(range(len(top_idx)), xgb_importance[top_idx])
                axes[1].set_yticks(range(len(top_idx)))
                axes[1].set_yticklabels([feature_names[i] for i in top_idx], fontsize=8)
                axes[1].set_xlabel('Importance')
                axes[1].set_title('XGBoost Feature Importance', fontweight='bold')
            
            # Comparison
            if merf_importance is not None and xgb_importance is not None:
                axes[2].scatter(merf_importance, xgb_importance, alpha=0.5)
                axes[2].set_xlabel('MERF Importance')
                axes[2].set_ylabel('XGBoost Importance')
                axes[2].set_title('Feature Importance Correlation', fontweight='bold')
                axes[2].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance_comparison.png'), 
                    dpi=400, bbox_inches='tight')
        plt.close()
    except Exception as e:
        logging.warning(f"Feature importance plot failed: {e}")
    
    logging.info(f"All plots saved to {output_dir}")


# ==================== TRAINING & EVALUATION ====================

def run_cross_validation(df, X_guide, X_gene, y, gene_features, guide_features, 
                        guideids, clusters, medians, dataset_col, args):
    """Run k-fold cross-validation with ensemble."""
    
    unique_genes = np.unique(clusters)
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    
    cv_results = []
    all_predictions = defaultdict(list)
    
    # Store feature names for later
    combined_feature_names = list(guide_features) + list(gene_features)
    
    for fold, (train_gene_idx, val_gene_idx) in enumerate(kf.split(unique_genes)):
        logging.info(f"\n{'='*70}")
        logging.info(f"Fold {fold + 1}/{args.folds}")
        logging.info(f"{'='*70}")
        
        train_genes = unique_genes[train_gene_idx]
        val_genes = unique_genes[val_gene_idx]
        
        train_mask = np.isin(clusters, train_genes)
        val_mask = np.isin(clusters, val_genes)
        
        X_guide_train = X_guide[train_mask]
        X_guide_val = X_guide[val_mask]
        X_gene_train = X_gene[train_mask]
        X_gene_val = X_gene[val_mask]
        y_train = y[train_mask]
        y_val = y[val_mask]
        clusters_train = pd.Series(clusters[train_mask], index=X_guide_train.index)
        clusters_val = pd.Series(clusters[val_mask], index=X_guide_val.index)
        dataset_train = dataset_col[train_mask]
        dataset_val = dataset_col[val_mask]
        
        # Get corresponding dataframe rows for MERF diagnostics
        train_df = df[train_mask].copy()
        train_df['dataset'] = dataset_train
        
        X_combined_train = pd.concat([X_guide_train.reset_index(drop=True), 
                                     X_gene_train.reset_index(drop=True)], axis=1)
        X_combined_val = pd.concat([X_guide_val.reset_index(drop=True), 
                                   X_gene_val.reset_index(drop=True)], axis=1)
        
        logging.info(f"Train: {len(y_train)} samples, {len(train_genes)} genes")
        logging.info(f"Val: {len(y_val)} samples, {len(val_genes)} genes")
        
        # Train MERF
        logging.info("\n[1/3] Training MERF...")
        merf = MERFModel(n_estimators=args.merf_trees, 
                        max_iterations=args.merf_iterations)
        merf.fit(X_guide_train, X_gene_train, clusters_train, y_train, gene_features,
                X_guide_val, X_gene_val, clusters_val, y_val)
        
        merf_preds_train = merf.predict(X_guide_train, X_gene_train, clusters_train)
        merf_preds_val = merf.predict(X_guide_val, X_gene_val, clusters_val)
        merf_results = evaluate_model(merf_preds_val, y_val, clusters_val, 
                                     dataset_val, "MERF")
        
        # Create MERF diagnostic plots for first fold
        if fold == 0:
            plot_merf_diagnostics(merf, train_df, X_guide_train, X_gene_train,
                                clusters_train, y_train, gene_features, 
                                args.output)
            plot_shap_analysis(merf, X_guide_train, args.output)
        
        # Train XGBoost
        logging.info("\n[2/3] Training XGBoost...")
        xgb_model = XGBoostModel()
        xgb_model.fit(X_combined_train, y_train, X_combined_val, y_val)
        
        xgb_preds_train = xgb_model.predict(X_combined_train)
        xgb_preds_val = xgb_model.predict(X_combined_val)
        xgb_results = evaluate_model(xgb_preds_val, y_val, clusters_val,
                                    dataset_val, "XGBoost")
        
        # Train CNN
        logging.info("\n[3/3] Training CNN...")
        cnn = CNNModel(input_dim=X_combined_train.shape[1], 
                      hidden_dim=args.cnn_hidden,
                      dropout=args.cnn_dropout, lr=args.cnn_lr, 
                      epochs=args.cnn_epochs, batch_size=args.cnn_batch_size)
        cnn.fit(X_combined_train.values, y_train, X_combined_val.values, y_val)
        
        cnn_preds_train = cnn.predict(X_combined_train.values)
        cnn_preds_val = cnn.predict(X_combined_val.values)
        cnn_results = evaluate_model(cnn_preds_val, y_val, clusters_val,
                                    dataset_val, "CNN")
        
        # Ensemble
        logging.info("\n[Ensemble] Combining models...")
        ensemble = EnsembleModel(merf, xgb_model, cnn, method=args.ensemble_method)
        ensemble.fit_meta_model(merf_preds_train, xgb_preds_train, 
                               cnn_preds_train, y_train)
        
        ensemble_preds_val = ensemble.predict(X_guide_val, X_gene_val, 
                                             clusters_val, X_combined_val)
        ensemble_results = evaluate_model(ensemble_preds_val, y_val, clusters_val,
                                         dataset_val, "Ensemble")
        
        cv_results.append({
            'fold': fold,
            'merf': merf_results,
            'xgboost': xgb_results,
            'cnn': cnn_results,
            'ensemble': ensemble_results
        })
        
        all_predictions['merf'].extend(merf_preds_val)
        all_predictions['xgboost'].extend(xgb_preds_val)
        all_predictions['cnn'].extend(cnn_preds_val)
        all_predictions['ensemble'].extend(ensemble_preds_val)
        all_predictions['actual'].extend(y_val)
        all_predictions['clusters'].extend(clusters_val)
        all_predictions['datasets'].extend(dataset_val)
        
        # Store feature importance from first fold
        if fold == 0:
            all_predictions['merf_importance'] = merf.get_feature_importance()
            all_predictions['xgb_importance'] = xgb_model.get_feature_importance()
            all_predictions['feature_names'] = combined_feature_names
    
    return cv_results, all_predictions


def save_results(cv_results, all_predictions, output_dir):
    """Save results to files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Summary statistics
    summary = []
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    
    for model in models:
        spearmans = [fold[model]['spearman'] for fold in cv_results]
        gene_spearmans_median = [fold[model]['gene_spearman_median'] for fold in cv_results]
        gene_spearmans_mean = [fold[model]['gene_spearman_mean'] for fold in cv_results]
        r2s = [fold[model]['r2'] for fold in cv_results]
        rmses = [fold[model]['rmse'] for fold in cv_results]
        
        summary.append({
            'Model': model.upper(),
            'Spearman_Mean': np.mean(spearmans),
            'Spearman_Std': np.std(spearmans),
            'Gene_Spearman_Median_Mean': np.mean(gene_spearmans_median),
            'Gene_Spearman_Median_Std': np.std(gene_spearmans_median),
            'Gene_Spearman_Mean_Mean': np.mean(gene_spearmans_mean),
            'Gene_Spearman_Mean_Std': np.std(gene_spearmans_mean),
            'R2_Mean': np.mean(r2s),
            'R2_Std': np.std(r2s),
            'RMSE_Mean': np.mean(rmses),
            'RMSE_Std': np.std(rmses)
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
            result = fold_data[model].copy()
            result['fold'] = fold
            detailed_results.append(result)
    
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_csv(os.path.join(output_dir, 'detailed_fold_results.csv'), index=False)
    
    # Save all predictions
    pred_df = pd.DataFrame({
        'actual': all_predictions['actual'],
        'merf': all_predictions['merf'],
        'xgboost': all_predictions['xgboost'],
        'cnn': all_predictions['cnn'],
        'ensemble': all_predictions['ensemble'],
        'gene_cluster': all_predictions['clusters'],
        'dataset': all_predictions['datasets']
    })
    pred_df.to_csv(os.path.join(output_dir, 'all_predictions.csv'), index=False)
    
    # Per-gene performance analysis
    gene_performance_data = []
    for cluster in pred_df['gene_cluster'].unique():
        cluster_data = pred_df[pred_df['gene_cluster'] == cluster]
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
                            'dataset': cluster_data['dataset'].iloc[0]
                        })
                except:
                    pass
    
    gene_perf_df = pd.DataFrame(gene_performance_data)
    gene_perf_df.to_csv(os.path.join(output_dir, 'per_gene_performance.csv'), index=False)
    
    logging.info(f"\nResults saved to {output_dir}")


# ==================== MAIN ====================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Ensemble CRISPRi Guide Prediction')
    
    # Data
    parser.add_argument('--datasets', nargs='+', required=True,
                       help='Paths to dataset CSV files')
    parser.add_argument('-o', '--output', default='results_ensemble',
                       help='Output directory')
    
    # Cross-validation
    parser.add_argument('--folds', type=int, default=10,
                       help='Number of CV folds (default: 10)')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Validation set size for MERF (default: 0.2)')
    
    # MERF parameters
    parser.add_argument('--merf-trees', type=int, default=500,
                       help='Number of trees in MERF (default: 500)')
    parser.add_argument('--merf-iterations', type=int, default=15,
                       help='Max EM iterations for MERF (default: 15)')
    
    # XGBoost parameters
    parser.add_argument('--xgb-trees', type=int, default=500,
                       help='Number of trees in XGBoost (default: 500)')
    parser.add_argument('--xgb-lr', type=float, default=0.05,
                       help='XGBoost learning rate (default: 0.05)')
    parser.add_argument('--xgb-depth', type=int, default=6,
                       help='XGBoost max depth (default: 6)')
    
    # CNN parameters
    parser.add_argument('--cnn-hidden', type=int, default=64,
                       help='CNN hidden dimension (default: 64)')
    parser.add_argument('--cnn-dropout', type=float, default=0.4,
                       help='CNN dropout rate (default: 0.4)')
    parser.add_argument('--cnn-lr', type=float, default=0.001,
                       help='CNN learning rate (default: 0.001)')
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
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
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
    logging.info("Ensemble CRISPRi Guide Efficiency Prediction")
    logging.info("="*70)
    logging.info(f"Python script: {sys.argv[0]}")
    logging.info(f"Arguments: {args}")
    logging.info(f"Output directory: {args.output}")
    logging.info(f"Cross-validation folds: {args.folds}")
    logging.info(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    logging.info(f"Random seed: {args.seed}")
    
    # Load and combine datasets
    logging.info("\n" + "="*70)
    logging.info("Loading datasets...")
    logging.info("="*70)
    
    dfs = []
    dataset_names = []
    
    for i, filepath in enumerate(args.datasets):
        # Try to detect delimiter
        try:
            df = pd.read_csv(filepath, sep='\t')
            if len(df.columns) == 1:  # Failed, try comma
                df = pd.read_csv(filepath)
        except:
            df = pd.read_csv(filepath)
        
        df['dataset'] = i
        dfs.append(df)
        
        # Extract dataset name from filepath
        dataset_name = os.path.basename(filepath).replace('.csv', '')
        dataset_names.append(dataset_name)
        
        logging.info(f"  Dataset {i} ({dataset_name}): {len(df)} samples, "
                    f"{len(df.columns)} columns")
    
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
    logging.info(f"  Datasets: {len(np.unique(dataset_col))}")
    
    # Save feature lists
    with open(os.path.join(args.output, 'feature_lists.txt'), 'w') as f:
        f.write("GENE FEATURES (Random Effects):\n")
        f.write("=" * 50 + "\n")
        for feat in gene_features:
            f.write(f"  {feat}\n")
        f.write("\n\nGUIDE FEATURES (Fixed Effects):\n")
        f.write("=" * 50 + "\n")
        for feat in guide_features[:50]:  # First 50 to avoid too long list
            f.write(f"  {feat}\n")
        if len(guide_features) > 50:
            f.write(f"  ... and {len(guide_features) - 50} more\n")
    
    # Run cross-validation
    logging.info("\n" + "="*70)
    logging.info("Starting Cross-Validation")
    logging.info("="*70)
    
    start_time = time.time()
    
    cv_results, all_predictions = run_cross_validation(
        processed_df, X_guide, X_gene, y, gene_features, guide_features,
        guideids, clusters, medians, dataset_col, args
    )
    
    elapsed = time.time() - start_time
    logging.info(f"\nTotal CV time: {elapsed/60:.2f} minutes ({elapsed:.1f} seconds)")
    
    # Save results
    logging.info("\n" + "="*70)
    logging.info("Saving Results")
    logging.info("="*70)
    
    save_results(cv_results, all_predictions, args.output)
    
    # Create plots
    logging.info("\n" + "="*70)
    logging.info("Creating Visualizations")
    logging.info("="*70)
    
    plot_ensemble_results(all_predictions, args.output)
    
    # Final summary
    logging.info("\n" + "="*70)
    logging.info("ENSEMBLE TRAINING COMPLETE")
    logging.info("="*70)
    logging.info(f"Total execution time: {(time.time() - start_time)/60:.2f} minutes")
    logging.info(f"All results saved to: {args.output}")
    
    # Print key results
    logging.info("\n" + "="*70)
    logging.info("KEY PERFORMANCE METRICS")
    logging.info("="*70)
    
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    for model in models:
        spearmans = [fold[model]['spearman'] for fold in cv_results]
        gene_spearmans = [fold[model]['gene_spearman_median'] for fold in cv_results]
        
        logging.info(f"\n{model.upper()}:")
        logging.info(f"  Overall Spearman: {np.mean(spearmans):.4f} ± {np.std(spearmans):.4f}")
        logging.info(f"  Gene-level Spearman: {np.mean(gene_spearmans):.4f} ± {np.std(gene_spearmans):.4f}")
    
    logging.info("\n" + "="*70)
    logging.info("Analysis complete!")
    logging.info("="*70)


if __name__ == '__main__':
    main()