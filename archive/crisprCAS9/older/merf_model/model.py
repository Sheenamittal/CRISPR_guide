#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 Guide RNA Efficiency Prediction
Streamlined Model Comparison Script
"""

import os
import sys
import time
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr, pearsonr
from merf import MERF

# ML models
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from lightgbm import LGBMRegressor

# DL frameworks
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

# Joblib and JSON for model saving
import joblib
import json
from datetime import datetime

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Set up logger
def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_file = open(os.path.join(output_dir, 'log.txt'), 'w')
    
    def log(message):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        log_file.write(log_message + "\n")
        log_file.flush()
    
    return log, log_file


# New helper: save a model bundle (estimator + scaler + headers + metadata)
def save_model_bundle(output_dir, estimator=None, scaler=None, headers=None, meta=None):
    os.makedirs(output_dir, exist_ok=True)
    meta = meta or {}
    meta.setdefault("saved_at", datetime.utcnow().isoformat() + "Z")

    # Save estimator (joblib for sklearn-like models)
    if estimator is not None:
        try:
            joblib.dump(estimator, os.path.join(output_dir, "estimator.joblib"))
            meta["estimator_saved"] = "estimator.joblib"
        except Exception:
            # fallback to pickle
            with open(os.path.join(output_dir, "estimator.pkl"), 'wb') as f:
                pickle.dump(estimator, f)
            meta["estimator_saved"] = "estimator.pkl"

    # Save scaler
    if scaler is not None:
        try:
            joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
            meta["scaler_saved"] = "scaler.joblib"
        except Exception:
            with open(os.path.join(output_dir, "scaler.pkl"), 'wb') as f:
                pickle.dump(scaler, f)
            meta["scaler_saved"] = "scaler.pkl"

    # Save headers
    if headers is not None:
        with open(os.path.join(output_dir, "headers.json"), 'w') as fh:
            json.dump(list(headers), fh)
        meta["headers"] = True

    # Write metadata
    with open(os.path.join(output_dir, "metadata.json"), 'w') as fh:
        json.dump(meta, fh, indent=2)

    return output_dir


# Dataset class for PyTorch
class CRISPRDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx], dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.float32)

# Base PyTorch Lightning Model class
class BaseModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss"
            }
        }
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('val_loss', loss)
        return loss

# CNN model
class CNN(BaseModel):
    def __init__(self, input_dim, seq_len=20):
        super().__init__()
        self.seq_len = seq_len
        # Ensure feature_dim is calculated correctly
        self.feature_dim = 4  # Base feature dimension for DNA sequences (A,C,G,T)
        
        # 1D CNN layers
        self.conv1 = nn.Conv1d(self.feature_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.dropout1 = nn.Dropout(0.3)
        
        # Calculate size after convolutions
        conv_out_size = seq_len // 2 * 64
        
        # Fully connected layers
        self.fc1 = nn.Linear(conv_out_size, 100)
        self.dropout2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(100, 1)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Reshape input for CNN - handle variable input sizes by padding or truncating
        if x.dim() == 2:
            # Ensure we have the right dimensions
            input_size = x.size(1)
            target_size = self.seq_len * self.feature_dim
            
            if input_size < target_size:
                # Pad
                padding = torch.zeros(batch_size, target_size - input_size)
                x = torch.cat([x, padding.to(x.device)], dim=1)
            elif input_size > target_size:
                # Truncate
                x = x[:, :target_size]
            
            # Reshape to [batch, features, sequence_length]
            x = x.reshape(batch_size, self.feature_dim, self.seq_len)
        
        # CNN layers
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        
        # Flatten
        x = x.view(batch_size, -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        
        return x.squeeze(1)

# LSTM model
class LSTM(BaseModel):
    def __init__(self, input_dim, seq_len=20):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = 4  # Base feature dimension for DNA sequences
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(128*2, 64)  # *2 for bidirectional
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Reshape input for LSTM - handle variable input sizes
        if x.dim() == 2:
            # Ensure we have the right dimensions
            input_size = x.size(1)
            target_size = self.seq_len * self.feature_dim
            
            if input_size < target_size:
                # Pad
                padding = torch.zeros(batch_size, target_size - input_size)
                x = torch.cat([x, padding.to(x.device)], dim=1)
            elif input_size > target_size:
                # Truncate
                x = x[:, :target_size]
            
            # Reshape to [batch, sequence_length, features]
            x = x.reshape(batch_size, self.seq_len, self.feature_dim)
        
        # LSTM layer
        lstm_out, _ = self.lstm(x)
        
        # Get the output from the last time step
        lstm_out = lstm_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x.squeeze(1)

# GRU model
class GRU(BaseModel):
    def __init__(self, input_dim, seq_len=20):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = 4  # Base feature dimension for DNA sequences
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(128*2, 64)  # *2 for bidirectional
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Reshape input for GRU - handle variable input sizes
        if x.dim() == 2:
            # Ensure we have the right dimensions
            input_size = x.size(1)
            target_size = self.seq_len * self.feature_dim
            
            if input_size < target_size:
                # Pad
                padding = torch.zeros(batch_size, target_size - input_size)
                x = torch.cat([x, padding.to(x.device)], dim=1)
            elif input_size > target_size:
                # Truncate
                x = x[:, :target_size]
            
            # Reshape to [batch, sequence_length, features]
            x = x.reshape(batch_size, self.seq_len, self.feature_dim)
        
        # GRU layer
        gru_out, _ = self.gru(x)
        
        # Get the output from the last time step
        gru_out = gru_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(gru_out))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x.squeeze(1)

# Add to your imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin
import numpy as np
import pandas as pd
from scipy import optimize

# MERF Model Implementation
# MERF Model Implementation - Fixed Version
# MERF Model Implementation - Fully Fixed Version
class MERF(BaseEstimator, RegressorMixin):
    """Mixed Effects Random Forest.
    This class implements a Mixed Effects Random Forest model, which combines
    a random forest with a linear mixed effects model to account for both
    fixed and random effects in the data.
    """
    
    def __init__(self, n_estimators=100, min_samples_leaf=2, max_features=None,
                 max_iter=10, tol=1e-4, random_state=None):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # Initialize the random forest
        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state
        )
        
        # Random effects parameters
        self.cluster_ids = None
        self.b = None  # Random effects coefficients
        self.Z = None  # Random effects design matrix
        self.sigma2 = None  # Residual variance
        self.D = None  # Random effects covariance
        
    def fit(self, X, y, groups):
        """Fit the MERF model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input features.
        y : array-like of shape (n_samples,)
            The target values.
        groups : array-like of shape (n_samples,)
            The group labels for the samples.
            
        Returns
        -------
        self : object
            Returns self.
        """
        # Store the original data
        self.X = X
        self.y = y
        
        # Store unique cluster IDs
        self.cluster_ids = np.unique(groups)
        n_clusters = len(self.cluster_ids)
        
        # Create a mapping from cluster IDs to indices
        cluster_map = {c: i for i, c in enumerate(self.cluster_ids)}
        
        # Create the random effects design matrix (one-hot encoding of groups)
        n_samples = len(y)
        self.Z = np.zeros((n_samples, n_clusters))
        for i, g in enumerate(groups):
            self.Z[i, cluster_map[g]] = 1
        
        # Initialize random effects coefficients
        self.b = np.zeros(n_clusters)
        
        # Initialize variance parameters
        self.sigma2 = 1.0
        self.D = np.eye(n_clusters)
        
        # Initial fit of the random forest (before starting EM)
        self.rf.fit(X, y)
        
        # EM algorithm for fitting
        for i in range(self.max_iter):
            # E-step: Compute random effects
            old_b = self.b.copy()
            self._estep()
            
            # M-step: Update fixed effects (RF) and variance components
            self._mstep()
            
            # Check for convergence
            if np.allclose(old_b, self.b, rtol=self.tol):
                break
        
        return self
    
    def _estep(self):
        """E-step: Compute random effects."""
        # Compute RF predictions
        f = self.rf.predict(self.X)
        
        # Compute residuals
        r = self.y - f
        
        # Compute random effects using ridge regression approach
        # to ensure numerical stability
        ZtZ = self.Z.T @ self.Z
        n_clusters = len(self.cluster_ids)
        ridge_lambda = 1e-6  # Small ridge penalty for stability
        v_inv = np.linalg.inv(ZtZ + ridge_lambda * np.eye(n_clusters))
        self.b = v_inv @ self.Z.T @ r
    
    def _mstep(self):
        """M-step: Update fixed effects and variance components."""
        # Adjust target values by removing random effects
        y_adj = self.y - self.Z @ self.b
        
        # Train RF on adjusted targets
        self.rf.fit(self.X, y_adj)
        
        # Compute residuals with new RF
        f = self.rf.predict(self.X)
        r = self.y - f - self.Z @ self.b
        
        # Update variance components
        self.sigma2 = np.mean(r ** 2)
        
        # Update random effects covariance
        # Fix: don't use axis=0 for a 1D array
        self.D = np.diag(np.maximum(1e-6, self.b ** 2))
    
    def predict(self, X, groups=None):
        """Predict using the MERF model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input features.
        groups : array-like of shape (n_samples,), optional
            The group labels for the samples. If provided, random effects
            are included in the prediction. If not, only the fixed effects
            are used.
            
        Returns
        -------
        y_pred : array-like of shape (n_samples,)
            The predicted values.
        """
        # Compute RF predictions (fixed effects)
        y_pred = self.rf.predict(X)
        
        # Add random effects if groups are provided
        if groups is not None:
            # Create design matrix for new data
            Z_new = np.zeros((len(X), len(self.cluster_ids)))
            
            for i, g in enumerate(groups):
                if g in self.cluster_ids:
                    idx = np.where(self.cluster_ids == g)[0][0]
                    Z_new[i, idx] = 1
            
            # Add random effects
            y_pred += Z_new @ self.b
        
        return y_pred


# DNA sequence encoding
def encode_sequence(sequence):
    """One-hot encode a DNA sequence."""
    mapping = {
        'A': [1, 0, 0, 0], 
        'C': [0, 1, 0, 0], 
        'G': [0, 0, 1, 0], 
        'T': [0, 0, 0, 1],
        'N': [0.25, 0.25, 0.25, 0.25]
    }
    
    # Process the sequence
    encoded = []
    sequence = sequence.upper()
    for nucleotide in sequence:
        if nucleotide in mapping:
            encoded.extend(mapping[nucleotide])
        else:
            encoded.extend(mapping['N'])
    
    return np.array(encoded)

# Load and preprocess datasets
def load_datasets(dataset_paths, dataset_names):
    """Load and preprocess specified datasets."""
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
            # Load dataset
            df = pd.read_csv(dataset_paths[name], sep='\t')
            df['dataset'] = name
            
            # Standardize column names across datasets
            col_mappings = {
                'sequence': ['sequence', 'sgRNA', 'guide', 'spacer', 'target'],
                'efficiency': ['efficiency', 'activity', 'score', 'cutting_efficiency', 'indel_frequency', 'log2FC']
            }
            
            # Find appropriate columns
            for target_col, potential_cols in col_mappings.items():
                if target_col not in df.columns:
                    for alt_col in potential_cols:
                        if alt_col in df.columns:
                            df[target_col] = df[alt_col]
                            break
            
            # Check if we have the required columns now
            if not all(col in df.columns for col in ['sequence', 'efficiency']):
                print(f"Error: Could not find required columns in {name} dataset")
                continue
            
            # Basic filtering - ensure sequences are valid DNA
            df = df[df['sequence'].str.contains('^[ACGTN]+$', case=False)]
            
            # Ensure efficiency scores are numeric
            df['efficiency'] = pd.to_numeric(df['efficiency'], errors='coerce')
            df = df.dropna(subset=['efficiency'])
            
            # Normalize efficiency scores to 0-1 range if needed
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
    
    # Combine all datasets
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_df)} entries")
    
    return combined_df

# Feature extraction pipeline
def prepare_data(df):
    """Process sequences and extract features."""
    print("Extracting features from sequences...")
    
    X = []
    y = []
    dataset_labels = []
    sequences = []
    
    for idx, row in df.iterrows():
        sequence = row['sequence'].upper()
        if len(sequence) < 10:  # Skip very short sequences
            continue
            
        try:
            # Get one-hot encoding of the sequence
            features = encode_sequence(sequence)
            X.append(features)
            y.append(row['efficiency'])
            dataset_labels.append(row['dataset'])
            sequences.append(sequence)
            
            if (idx + 1) % 1000 == 0:
                print(f"  Processed {idx + 1} sequences")
        except Exception as e:
            print(f"Error processing sequence {idx}: {str(e)}")
    
    X = np.array(X)
    y = np.array(y)
    
    # Create metadata DataFrame
    metadata = pd.DataFrame({
        'sequence': sequences,
        'efficiency': y,
        'dataset': dataset_labels
    })
    
    print(f"Feature extraction complete. X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y, metadata

# Train and evaluate models
def train_and_evaluate_models(X, y, metadata, args, log):
    """Train and evaluate all models."""
    # Define available models
    all_models = {
    'rf': ('Random Forest', lambda: RandomForestRegressor(n_estimators=100, random_state=42)),
    'xgb': ('XGBoost', lambda: xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
    'lgbm': ('LightGBM', lambda: LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
    'merf': ('Mixed Effects RF', lambda: MERF(n_estimators=100, random_state=42)),
    'cnn': ('CNN', lambda input_dim: CNN(input_dim)),
    'lstm': ('LSTM', lambda input_dim: LSTM(input_dim)),
    'gru': ('GRU', lambda input_dim: GRU(input_dim))
}
    
    # Select models to train
    if args.models.lower() == 'all':
        selected_models = list(all_models.keys())
    else:
        selected_models = args.models.lower().split(',')
    
    # Ensure selected models exist
    valid_models = [m for m in selected_models if m in all_models]
    if len(valid_models) != len(selected_models):
        invalid = set(selected_models) - set(valid_models)
        log(f"Warning: Invalid models specified: {', '.join(invalid)}")
    
    selected_models = valid_models
    log(f"Selected models: {', '.join(selected_models)}")
    
    # Prepare for cross-validation
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    
    # Results storage
    results = {
        'model': [],
        'fold': [],
        'mse': [],
        'rmse': [],
        'r2': [],
        'pearson': [],
        'spearman': []
    }
    
    # For each fold in cross-validation
    for fold, (train_idx, test_idx) in enumerate(kf.split(range(len(y)))):
        log(f"Fold {fold+1}/{args.folds}")
        
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Further split train into train/val for DL models
        train_idx_inner, val_idx = train_test_split(np.arange(len(X_train)), test_size=args.test_size, random_state=42)
        X_train_inner, X_val = X_train[train_idx_inner], X_train[val_idx]
        y_train_inner, y_val = y_train[train_idx_inner], y_train[val_idx]
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train_inner_scaled = scaler.transform(X_train_inner)
        X_val_scaled = scaler.transform(X_val)

        # create simple headers so bundle remains self-describing
        headers = [f"feature_{i}" for i in range(X_train_scaled.shape[1])]
    
        # Train and evaluate each model
        for model_name in selected_models:
            model_label, model_constructor = all_models[model_name]
            log(f"  Training {model_label}...")
            
            try:
                if model_name in ['rf', 'xgb', 'lgbm']:
                    # Traditional ML models
                    model = model_constructor()
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    
                    # Save model (old behaviour)
                    model_file = os.path.join(args.output, f"{model_name}_fold{fold}.pkl")
                    with open(model_file, 'wb') as f:
                        pickle.dump(model, f)

                    # Save model bundle (new)
                    save_model_bundle(os.path.join(args.output, 'models', f"{model_name}_fold{fold}"), estimator=model, scaler=scaler, headers=headers, meta={"model_file": model_file, "model_type": model_name})
                    
                    # Plot feature importance for the first fold
                    if fold == 0 and hasattr(model, 'feature_importances_'):
                        plt.figure(figsize=(10, 8))
                        importances = model.feature_importances_
                        indices = np.argsort(importances)[-20:]  # Top 20 features
                        plt.barh(range(20), importances[indices])
                        plt.yticks(range(20), [f"Feature {i}" for i in indices])
                        plt.title(f"Feature Importance - {model_label}")
                        plt.tight_layout()
                        plt.savefig(os.path.join(args.output, f"{model_name}_importance.png"))
                        plt.close()
                elif model_name == 'merf':
                    # Get dataset labels as groups
                    train_groups = metadata.iloc[train_idx]['dataset'].values
                    test_groups = metadata.iloc[test_idx]['dataset'].values
                    
                    model = model_constructor()
                    model.fit(X_train_scaled, y_train, groups=train_groups)
                    y_pred = model.predict(X_test_scaled, groups=test_groups)
                    
                    # Save model (old behaviour)
                    model_file = os.path.join(args.output, f"{model_name}_fold{fold}.pkl")
                    with open(model_file, 'wb') as f:
                        pickle.dump(model, f)

                    # Save model bundle (new)
                    save_model_bundle(os.path.join(args.output, 'models', f"{model_name}_fold{fold}"), estimator=model, scaler=scaler, headers=headers, meta={"model_file": model_file, "model_type": model_name})
                
                else:  # DL models
                    # Prepare PyTorch datasets
                    train_dataset = CRISPRDataset(X_train_inner_scaled, y_train_inner)
                    val_dataset = CRISPRDataset(X_val_scaled, y_val)
                    test_dataset = CRISPRDataset(X_test_scaled, y_test)
                    
                    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
                    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
                    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
                    
                    # Define callbacks
                    early_stop = EarlyStopping(
                        monitor='val_loss',
                        patience=args.patience,
                        verbose=False,
                        mode='min'
                    )
                    
                    checkpoint_callback = ModelCheckpoint(
                        monitor='val_loss',
                        dirpath=args.output,
                        filename=f'{model_name}_fold{fold}',
                        save_top_k=1,
                        mode='min'
                    )
                    
                    logger = TensorBoardLogger(args.output, name=f"{model_name}_fold{fold}")
                    
                    # Initialize model
                    input_dim = X_train.shape[1]
                    model = model_constructor(input_dim)
                    
                    # Train model
                    trainer = pl.Trainer(
                        max_epochs=args.epochs,
                        callbacks=[early_stop, checkpoint_callback],
                        logger=logger,
                        log_every_n_steps=10,
                        enable_progress_bar=True,
                        accelerator='auto',  # Automatically detects device (CPU or GPU)
                        devices=1
                    )
                    
                    trainer.fit(model, train_loader, val_loader)
                    
                    # Load best model for evaluation
                    best_model_path = checkpoint_callback.best_model_path
                    if os.path.exists(best_model_path):
                        if model_name == 'cnn':
                            model = CNN.load_from_checkpoint(best_model_path)
                        elif model_name == 'lstm':
                            model = LSTM.load_from_checkpoint(best_model_path)
                        elif model_name == 'gru':
                            model = GRU.load_from_checkpoint(best_model_path)
                    
                    # Predict on test set
                    model.eval()
                    y_pred = []
                    with torch.no_grad():
                        for X_batch, _ in test_loader:
                            y_batch_pred = model(X_batch).cpu().numpy()
                            y_pred.extend(y_batch_pred)
                    y_pred = np.array(y_pred)

                    # Save model checkpoint path as metadata bundle (DL)
                    dl_bundle_dir = os.path.join(args.output, 'models', f"{model_name}_fold{fold}")
                    os.makedirs(dl_bundle_dir, exist_ok=True)
                    meta = {"model_type": model_name, "checkpoint": best_model_path}
                    with open(os.path.join(dl_bundle_dir, 'metadata.json'), 'w') as fh:
                        json.dump(meta, fh, indent=2)

                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_test, y_pred)
                pearson_corr, _ = pearsonr(y_test, y_pred)
                spearman_corr, _ = spearmanr(y_test, y_pred)
                
                # Store results
                results['model'].append(model_label)
                results['fold'].append(fold + 1)
                results['mse'].append(mse)
                results['rmse'].append(rmse)
                results['r2'].append(r2)
                results['pearson'].append(pearson_corr)
                results['spearman'].append(spearman_corr)
                
                # Log results
                log(f"    {model_label} - Fold {fold+1} Results:")
                log(f"      MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
                log(f"      Pearson: {pearson_corr:.4f}, Spearman: {spearman_corr:.4f}")
                
                # Plot predictions vs actual for first fold
                if fold == 0:
                    plt.figure(figsize=(8, 8))
                    plt.scatter(y_test, y_pred, alpha=0.5)
                    plt.plot([0, 1], [0, 1], 'r--')
                    plt.xlabel('Actual Efficiency')
                    plt.ylabel('Predicted Efficiency')
                    plt.title(f"{model_label} - Predictions vs Actual")
                    plt.savefig(os.path.join(args.output, f"{model_name}_preds.png"))
                    plt.close()
                
            except Exception as e:
                log(f"    Error training {model_label}: {str(e)}")
                import traceback
                log(traceback.format_exc())
    
    # Convert results to DataFrame and save
    results_df = pd.DataFrame(results)
    results_file = os.path.join(args.output, "model_comparison_results.csv")
    results_df.to_csv(results_file, index=False)
    
    # Calculate and display average results
    avg_results = results_df.groupby('model').mean().reset_index()
    avg_results = avg_results.sort_values('rmse')
    
    log("\nModel Comparison - Average Performance:")
    for _, row in avg_results.iterrows():
        log(f"{row['model']}:")
        log(f"  RMSE: {row['rmse']:.4f}, R²: {row['r2']:.4f}")
        log(f"  Pearson: {row['pearson']:.4f}, Spearman: {row['spearman']:.4f}")
    
    # Plot average performance comparison
    plt.figure(figsize=(12, 8))
    
    # RMSE (lower is better)
    plt.subplot(2, 2, 1)
    sns.barplot(x='model', y='rmse', data=avg_results)
    plt.title('RMSE by Model (Lower is Better)')
    plt.xticks(rotation=45)
    
    # R² (higher is better)
    plt.subplot(2, 2, 2)
    sns.barplot(x='model', y='r2', data=avg_results)
    plt.title('R² by Model (Higher is Better)')
    plt.xticks(rotation=45)
    
    # Pearson correlation (higher is better)
    plt.subplot(2, 2, 3)
    sns.barplot(x='model', y='pearson', data=avg_results)
    plt.title('Pearson Correlation by Model')
    plt.xticks(rotation=45)
    
    # Spearman correlation (higher is better)
    plt.subplot(2, 2, 4)
    sns.barplot(x='model', y='spearman', data=avg_results)
    plt.title('Spearman Correlation by Model')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "model_comparison.png"))
    plt.close()
    
    return results_df, avg_results

def main():
    start_time = time.time()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="CRISPR-Cas9 Guide RNA Efficiency Prediction")
    parser.add_argument("-d", "--datasets", type=str, default='all', 
                        help="Comma-separated list of datasets to use, e.g. 'wang,doench,hart' or 'all'")
    parser.add_argument("-o", "--output", default="cas9_results", 
                        help="Output folder name (default: cas9_results)")
    parser.add_argument("-m", "--models", type=str, default='all',
                        help="Comma-separated list of models to train, e.g. 'rf,xgb,cnn,lstm,gru' or 'all'")
    parser.add_argument("-f", "--folds", type=int, default=5,
                        help="Number of cross-validation folds (default: 5)")
    parser.add_argument("-t", "--test_size", type=float, default=0.2,
                        help="Test set size for validation (default: 0.2)")
    parser.add_argument("-e", "--epochs", type=int, default=50,
                        help="Maximum epochs for DL models (default: 50)")
    parser.add_argument("-b", "--batch_size", type=int, default=64,
                        help="Batch size for DL models (default: 64)")
    parser.add_argument("-p", "--patience", type=int, default=10,
                        help="Patience for early stopping (default: 10)")
    
    args = parser.parse_args()
    
    # Create output directory
    try:
        os.makedirs(args.output, exist_ok=True)
    except Exception as e:
        print(f"Error creating output directory: {str(e)}")
        sys.exit(1)
    
    # Setup logging
    log, log_file = setup_logger(args.output)
    
    log(f"Script started: {sys.argv[0]}")
    log(f"Arguments: {args}")
    
    # Dataset paths - update with your actual dataset paths
    DATASET_PATHS = {
        'cui': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E18_Cui.csv', 
        'wang': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/Wang_dataset.csv',
        'rousset': '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E75_Rousset.csv'
    }
    
    try:
        # Load datasets
        data = load_datasets(DATASET_PATHS, args.datasets)
        
        # Process data
        X, y, metadata = prepare_data(data)
        
        # Train and evaluate models
        results_df, avg_results = train_and_evaluate_models(X, y, metadata, args, log)
        
        # Save average results
        avg_results_file = os.path.join(args.output, "avg_results.csv")
        avg_results.to_csv(avg_results_file, index=False)
        
        # Save metadata
        metadata_file = os.path.join(args.output, "metadata.csv")
        metadata.to_csv(metadata_file, index=False)
        
        # Script execution time
        elapsed_time = time.time() - start_time
        log(f"\nScript execution completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        
    except Exception as e:
        log(f"Error in execution: {str(e)}")
        import traceback
        log(traceback.format_exc())
    
    finally:
        # Close log file
        log_file.close()

if __name__ == "__main__":
    main()