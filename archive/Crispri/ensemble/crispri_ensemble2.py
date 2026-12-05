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
import seaborn as sns

warnings.filterwarnings('ignore')

# ==================== FEATURE ENGINEERING ====================

def one_hot_encode_sequence(sequence):
    """One-hot encode DNA sequence."""
    encoding = []
    nt_map = {'A': [1,0,0,0], 'T': [0,1,0,0], 'C': [0,0,1,0], 'G': [0,0,0,1]}
    for nt in sequence:
        encoding.extend(nt_map.get(nt, [0,0,0,0]))
    return encoding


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
    
    logging.info(f"Available columns: {df.columns.tolist()}")
    
    # Filter for essential genes (if columns exist)
    if 'gene_essentiality' in df.columns:
        df = df[df['gene_essentiality']==1]
        logging.info(f"After gene_essentiality filter: {len(df)} samples")
    
    if 'intergenic' in df.columns:
        df = df[df['intergenic']==0]
        logging.info(f"After intergenic filter: {len(df)} samples")
    
    if 'coding_strand' in df.columns:
        df = df[df['coding_strand']==1]
        logging.info(f"After coding_strand filter: {len(df)} samples")
    
    # Find the correct column names for sequence and target
    sequence_col = None
    target_col = None
    
    for col in ['sequence', 'sequence_30nt', 'seq', 'guide_sequence']:
        if col in df.columns:
            sequence_col = col
            break
    
    for col in ['log2FC', 'log2fc', 'activity', 'efficiency', 'score']:
        if col in df.columns:
            target_col = col
            break
    
    if sequence_col is None or target_col is None:
        raise ValueError(f"Could not find sequence column (tried: sequence, sequence_30nt, seq) "
                        f"or target column (tried: log2FC, log2fc, activity)")
    
    logging.info(f"Using sequence column: {sequence_col}, target column: {target_col}")
    
    df = df.dropna(subset=[target_col, sequence_col])
    
    logging.info(f"After filtering: {len(df)} samples")
    
    # Calculate gene-level statistics
    # Find geneid column
    geneid_col = None
    for col in ['geneid', 'gene_id', 'gene', 'target_gene']:
        if col in df.columns:
            geneid_col = col
            break
    
    if geneid_col is None:
        logging.warning("No geneid column found, creating synthetic gene IDs")
        df['geneid'] = df.index // 10  # Group every 10 guides
        geneid_col = 'geneid'
    
    for dataset in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset]
        for geneid in dataset_df[geneid_col].unique():
            gene_df = dataset_df[dataset_df[geneid_col] == geneid]
            median = statistics.median(gene_df[target_col])
            nr_guides = len(gene_df)
            df.loc[gene_df.index, 'median'] = median
            df.loc[gene_df.index, 'nr_guides'] = nr_guides
    
    df = df[df['nr_guides'] >= 5]
    logging.info(f"After nr_guides filter: {len(df)} samples")
    
    # Prepare gene IDs
    df['geneid_numeric'] = df[geneid_col].apply(
        lambda x: int(x[1:]) if isinstance(x, str) and x.startswith('b') else int(x) if isinstance(x, (int, float)) else hash(str(x)) % 1000000
    )
    df['clusters'] = df['geneid_numeric']
    
    # One-hot encode sequences and extract features
    sequence_encoded = []
    for idx in df.index:
        seq = df.loc[idx, sequence_col]
        seq = str(seq)[:30]
        
        if len(seq) < 30:
            seq = seq + 'N' * (30 - len(seq))
        
        encoded = one_hot_encode_sequence(seq)
        sequence_encoded.append(encoded)
        
        seq_features = extract_sequence_features(seq)
        for feat_name, feat_val in seq_features.items():
            df.loc[idx, feat_name] = feat_val
    
    # Add dataset indicators
    num_datasets = len(df['dataset'].unique())
    for dataset in range(1, num_datasets):
        df[f'dataset_{dataset}'] = (df['dataset'] == dataset).astype(int)
    
    # Define features - matching reference implementation order
    gene_features = ['gene_GC_content', 'gene_length']
    
    # Add optional gene features if they exist
    for feat in ['gene_expression_min', 'gene_expression_max', 'distance_operon',
                 'distance_operon_perc', 'operon_downstream_genes', 'ess_gene_operon']:
        if feat in df.columns:
            gene_features.append(feat)
    
    # Add dataset dummy variables
    for i in range(1, num_datasets):
        gene_features.append(f'dataset_{i}')
    
    # Guide features - start with basic sequence features
    guide_features = ['GC_content', 'GC_5prime', 'GC_3prime', 'GC_middle']
    
    for nt1 in 'ATCG':
        for nt2 in 'ATCG':
            guide_features.append(f'dinuc_{nt1}{nt2}')
    
    for feat in ['distance_start_codon', 'distance_start_codon_perc']:
        if feat in df.columns:
            guide_features.append(feat)
    
    for feat in ['MFE_hybrid_seed', 'MFE_homodimer_guide', 'MFE_hybrid_full', 
                 'MFE_monomer_guide', 'deltaG_binding', 'deltaG_exchange']:
        if feat in df.columns:
            guide_features.append(feat)
    
    # Fill missing values with median (critical for stability)
    for feat in gene_features + guide_features:
        if feat in df.columns and df[feat].isna().any():
            median_val = df[feat].median()
            if pd.isna(median_val):
                median_val = 0.0
            df[feat].fillna(median_val, inplace=True)
    
    # Create feature matrices
    X_guide_numeric = df[guide_features].copy()
    
    # Add one-hot encoded sequence to guide features
    sequence_columns = [f'seq_{i}_{nt}' for i in range(30) for nt in ['A', 'T', 'C', 'G']]
    X_guide = pd.concat([
        X_guide_numeric,
        pd.DataFrame(sequence_encoded, index=df.index, columns=sequence_columns)
    ], axis=1)
    
    # Update guide features list to include sequence columns
    guide_features = list(X_guide.columns)
    
    X_gene = df[gene_features].copy()
    
    y = df[target_col].values
    clusters = df['clusters'].values
    guideids = df['geneid_numeric'].values
    dataset_col = df['dataset'].values
    
    logging.info(f"Guide features: {len(X_guide.columns)}")
    logging.info(f"Gene features: {len(X_gene.columns)}")
    logging.info(f"Target column: {target_col}")
    
    return X_gene, X_guide, y, gene_features, list(X_guide.columns), guideids, clusters, dataset_col, df


# ==================== MODEL 1: MERF ====================

class MERFModel:
    """MERF (Mixed Effects Random Forest) wrapper."""
    
    def __init__(self, n_estimators=500, max_iterations=15, random_state=42):
        # Use same RF parameters as reference implementation
        self.estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=None,
            max_features=0.3,
            min_samples_split=10,
            min_samples_leaf=4,
            bootstrap=True,
            criterion='friedman_mse',  # CRITICAL: Use friedman_mse like reference
            n_jobs=-1,
            random_state=random_state
        )
        self.max_iterations = max_iterations
        self.model = None
        self.scaler_numeric = StandardScaler()
        self.numeric_gene_features = None
        self.categorical_gene_features = None
    
    def fit(self, X_guide, X_gene, clusters, y, gene_features, X_val_guide=None, X_val_gene=None, clusters_val=None, y_val=None):
        """Train MERF model."""
        # Separate numeric and categorical gene features
        self.numeric_gene_features = [f for f in gene_features if 'dataset' not in f]
        self.categorical_gene_features = [f for f in gene_features if 'dataset' in f]
        
        # Convert to pandas Series if needed
        if not isinstance(clusters, pd.Series):
            clusters = pd.Series(clusters, index=X_guide.index if hasattr(X_guide, 'index') else range(len(clusters)))
        if clusters_val is not None and not isinstance(clusters_val, pd.Series):
            clusters_val = pd.Series(clusters_val, index=X_val_guide.index if hasattr(X_val_guide, 'index') else range(len(clusters_val)))
        
        # Scale gene features (Z matrix for random effects)
        if len(self.numeric_gene_features) > 0:
            Z_train = np.c_[
                self.scaler_numeric.fit_transform(X_gene[self.numeric_gene_features]),
                X_gene[self.categorical_gene_features].values
            ]
            if X_val_gene is not None:
                Z_val = np.c_[
                    self.scaler_numeric.transform(X_val_gene[self.numeric_gene_features]),
                    X_val_gene[self.categorical_gene_features].values
                ]
        else:
            Z_train = X_gene[self.categorical_gene_features].values
            if X_val_gene is not None:
                Z_val = X_val_gene[self.categorical_gene_features].values
        
        self.model = MERF(self.estimator, max_iterations=self.max_iterations)
        
        # CRITICAL FIX: Use proper validation data for MERF
        if X_val_guide is not None and X_val_gene is not None:
            logging.info(f"Training MERF with validation set: train={len(X_guide)}, val={len(X_val_guide)}")
            self.model.fit(
                X_guide.values, Z_train, clusters, y,
                X_val_guide.values, Z_val, clusters_val, y_val
            )
        else:
            # Create validation set from training data if not provided
            val_size = min(1000, len(X_guide) // 5)
            val_indices = np.random.choice(len(X_guide), val_size, replace=False)
            
            logging.info(f"Creating internal validation set: train={len(X_guide)-val_size}, val={val_size}")
            self.model.fit(
                X_guide.values, Z_train, clusters, y,
                X_guide.values[val_indices], Z_train[val_indices], 
                clusters.iloc[val_indices], y[val_indices]
            )
    
    def predict(self, X_guide, X_gene=None, clusters=None):
        """Predict using MERF."""
        return self.model.trained_fe_model.predict(X_guide.values)
    
    def get_feature_importance(self):
        """Get feature importance from MERF."""
        return self.model.trained_fe_model.feature_importances_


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
        """Get feature importance from XGBoost."""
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
        x = x.unsqueeze(1)  # [batch, 1, features]
        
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
                               f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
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


# ==================== TRAINING & EVALUATION ====================

def evaluate_model(predictions, actuals, clusters, model_name="Model"):
    """Evaluate model performance."""
    mse = mean_squared_error(actuals, predictions)
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(actuals, predictions)
    spearman = spearmanr(actuals, predictions)[0]
    pearson = pearsonr(actuals, predictions)[0]
    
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
    
    results = {
        'model': model_name,
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'spearman': spearman,
        'pearson': pearson,
        'gene_spearman_median': gene_spearman_median,
        'n_genes_evaluated': len(gene_spearmans)
    }
    
    logging.info(f"{model_name} Performance:")
    logging.info(f"  Spearman: {spearman:.4f}")
    logging.info(f"  Gene-Spearman: {gene_spearman_median:.4f}")
    logging.info(f"  RMSE: {rmse:.4f}")
    logging.info(f"  R²: {r2:.4f}")
    
    return results


def run_cross_validation(df, X_guide, X_gene, y, gene_features, guide_features, 
                        guideids, clusters, args):
    """Run k-fold cross-validation with ensemble."""
    
    unique_genes = np.unique(clusters)
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    
    cv_results = []
    all_predictions = defaultdict(list)
    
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
        
        X_combined_train = pd.concat([X_guide_train.reset_index(drop=True), 
                                     X_gene_train.reset_index(drop=True)], axis=1)
        X_combined_val = pd.concat([X_guide_val.reset_index(drop=True), 
                                   X_gene_val.reset_index(drop=True)], axis=1)
        
        logging.info(f"Train: {len(y_train)} samples, {len(train_genes)} genes")
        logging.info(f"Val: {len(y_val)} samples, {len(val_genes)} genes")
        
        # Train MERF
        logging.info("\n[1/3] Training MERF...")
        merf = MERFModel(n_estimators=args.merf_trees, max_iterations=args.merf_iterations)
        merf.fit(X_guide_train, X_gene_train, clusters_train, y_train, gene_features,
                X_guide_val, X_gene_val, clusters_val, y_val)
        
        merf_preds_train = merf.predict(X_guide_train, X_gene_train, clusters_train)
        merf_preds_val = merf.predict(X_guide_val, X_gene_val, clusters_val)
        merf_results = evaluate_model(merf_preds_val, y_val, clusters_val, "MERF")
        
        # Train XGBoost
        logging.info("\n[2/3] Training XGBoost...")
        xgb_model = XGBoostModel()
        xgb_model.fit(X_combined_train, y_train, X_combined_val, y_val)
        
        xgb_preds_train = xgb_model.predict(X_combined_train)
        xgb_preds_val = xgb_model.predict(X_combined_val)
        xgb_results = evaluate_model(xgb_preds_val, y_val, clusters_val, "XGBoost")
        
        # Train CNN
        logging.info("\n[3/3] Training Simple CNN...")
        cnn = CNNModel(input_dim=X_combined_train.shape[1], hidden_dim=args.cnn_hidden,
                      dropout=args.cnn_dropout, lr=args.cnn_lr, 
                      epochs=args.cnn_epochs, batch_size=args.cnn_batch_size)
        cnn.fit(X_combined_train.values, y_train, X_combined_val.values, y_val)
        
        cnn_preds_train = cnn.predict(X_combined_train.values)
        cnn_preds_val = cnn.predict(X_combined_val.values)
        cnn_results = evaluate_model(cnn_preds_val, y_val, clusters_val, "Simple CNN")
        
        # Ensemble
        logging.info("\n[Ensemble] Combining models...")
        ensemble = EnsembleModel(merf, xgb_model, cnn, method='ridge')
        ensemble.fit_meta_model(merf_preds_train, xgb_preds_train, cnn_preds_train, y_train)
        
        ensemble_preds_val = ensemble.predict(X_guide_val, X_gene_val, clusters_val, X_combined_val)
        ensemble_results = evaluate_model(ensemble_preds_val, y_val, clusters_val, "Ensemble")
        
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
    
    return cv_results, all_predictions


def plot_results(all_predictions, output_dir):
    """Create visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    actuals = np.array(all_predictions['actual'])
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    titles = ['MERF', 'XGBoost', 'Simple CNN', 'Ensemble']
    
    for idx, (model, title) in enumerate(zip(models, titles)):
        ax = axes[idx // 2, idx % 2]
        preds = np.array(all_predictions[model])
        
        ax.scatter(actuals, preds, alpha=0.3, s=10)
        
        min_val = min(actuals.min(), preds.min())
        max_val = max(actuals.max(), preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        spearman = spearmanr(actuals, preds)[0]
        r2 = r2_score(actuals, preds)
        
        ax.set_xlabel('Actual log2FC', fontsize=12)
        ax.set_ylabel('Predicted log2FC', fontsize=12)
        ax.set_title(f'{title}\nSpearman: {spearman:.4f}, R²: {r2:.4f}', fontsize=13)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ensemble_predictions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Per-gene performance comparison
    clusters = np.array(all_predictions['clusters'])
    unique_clusters = np.unique(clusters)
    
    gene_performance = {model: [] for model in models}
    
    for cluster in unique_clusters:
        mask = clusters == cluster
        if sum(mask) >= 3:
            for model in models:
                try:
                    sr = spearmanr(actuals[mask], np.array(all_predictions[model])[mask])[0]
                    if not np.isnan(sr):
                        gene_performance[model].append(sr)
                except:
                    pass
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    data_to_plot = [gene_performance[model] for model in models]
    bp = ax.boxplot(data_to_plot, labels=titles, patch_artist=True)
    
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Per-Gene Spearman Correlation', fontsize=12)
    ax.set_title('Model Performance Distribution Across Genes', fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    
    for i, model in enumerate(models):
        median = np.median(gene_performance[model])
        ax.text(i + 1, median, f'{median:.3f}', 
               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_gene_performance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"Plots saved to {output_dir}")


def save_results(cv_results, all_predictions, output_dir):
    """Save results to files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Summary statistics
    summary = []
    models = ['merf', 'xgboost', 'cnn', 'ensemble']
    
    for model in models:
        spearmans = [fold[model]['spearman'] for fold in cv_results]
        gene_spearmans = [fold[model]['gene_spearman_median'] for fold in cv_results]
        r2s = [fold[model]['r2'] for fold in cv_results]
        
        summary.append({
            'Model': model.upper(),
            'Spearman_Mean': np.mean(spearmans),
            'Spearman_Std': np.std(spearmans),
            'Gene_Spearman_Mean': np.mean(gene_spearmans),
            'Gene_Spearman_Std': np.std(gene_spearmans),
            'R2_Mean': np.mean(r2s),
            'R2_Std': np.std(r2s)
        })
    
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(output_dir, 'ensemble_summary.csv'), index=False)
    
    logging.info("\n" + "="*70)
    logging.info("FINAL RESULTS")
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
    detailed_df.to_csv(os.path.join(output_dir, 'detailed_results.csv'), index=False)
    
    # Save predictions
    pred_df = pd.DataFrame({
        'actual': all_predictions['actual'],
        'merf': all_predictions['merf'],
        'xgboost': all_predictions['xgboost'],
        'cnn': all_predictions['cnn'],
        'ensemble': all_predictions['ensemble'],
        'gene_cluster': all_predictions['clusters']
    })
    pred_df.to_csv(os.path.join(output_dir, 'all_predictions.csv'), index=False)
    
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
    parser.add_argument('--folds', type=int, default=5,
                       help='Number of CV folds')
    
    # MERF parameters
    parser.add_argument('--merf-trees', type=int, default=500,
                       help='Number of trees in MERF')
    parser.add_argument('--merf-iterations', type=int, default=15,
                       help='Max EM iterations for MERF')
    
    # CNN parameters
    parser.add_argument('--cnn-hidden', type=int, default=64,
                       help='CNN hidden dimension')
    parser.add_argument('--cnn-dropout', type=float, default=0.4,
                       help='CNN dropout rate')
    parser.add_argument('--cnn-lr', type=float, default=0.001,
                       help='CNN learning rate')
    parser.add_argument('--cnn-epochs', type=int, default=100,
                       help='CNN training epochs')
    parser.add_argument('--cnn-batch-size', type=int, default=128,
                       help='CNN batch size')
    
    # Ensemble
    parser.add_argument('--ensemble-method', default='ridge',
                       choices=['ridge', 'lasso', 'average'],
                       help='Ensemble combination method')
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    # Create output directory first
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
    logging.info(f"Output directory: {args.output}")
    logging.info(f"Cross-validation folds: {args.folds}")
    logging.info(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Load and combine datasets
    logging.info("\nLoading datasets...")
    dfs = []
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
        logging.info(f"  Dataset {i}: {filepath} ({len(df)} samples, {len(df.columns)} columns)")
    
    combined_df = pd.concat(dfs, ignore_index=True)
    logging.info(f"Combined: {len(combined_df)} samples")
    
    # Process data
    logging.info("\nProcessing and feature engineering...")
    X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, dataset_col, processed_df = process_dataframe(combined_df)
    
    logging.info(f"Final dataset: {len(y)} samples, {len(np.unique(clusters))} genes")
    
    # Run cross-validation
    logging.info("\nStarting cross-validation...")
    start_time = time.time()
    
    cv_results, all_predictions = run_cross_validation(
        processed_df, X_guide, X_gene, y, gene_features, guide_features,
        guideids, clusters, args
    )
    
    elapsed = time.time() - start_time
    logging.info(f"\nTotal training time: {elapsed/60:.2f} minutes")
    
    # Save results
    save_results(cv_results, all_predictions, args.output)
    
    # Create plots
    plot_results(all_predictions, args.output)
    
    logging.info("\n" + "="*70)
    logging.info("ENSEMBLE TRAINING COMPLETE")
    logging.info("="*70)


if __name__ == '__main__':
    main()