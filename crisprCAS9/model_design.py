#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 Guide RNA Efficiency Prediction
Model Comparison Script

This script trains and compares multiple ML/DL models for CRISPR-Cas9 guide efficiency prediction,
including traditional ML models (RandomForest, XGBoost, etc.) and DL models (CNN, LSTM, GRU).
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
import warnings
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr, pearsonr
import shap

# ML models
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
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

# Set seeds for reproducibility
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
sns.set_palette('Set2')

start_time = time.time()

# Parse command line arguments
parser = argparse.ArgumentParser(description="""
CRISPR-Cas9 Guide RNA Efficiency Prediction - Model Comparison
Train and compare multiple ML and DL models for CRISPR guide efficiency prediction.
""")

parser.add_argument("-d", "--datasets", type=str, default='all', 
                    help="Comma-separated list of datasets to use, e.g. 'wang,doench,hart' or 'all'")
parser.add_argument("-o", "--output", default="cas9_results", 
                    help="Output folder name (default: cas9_results)")
parser.add_argument("-m", "--models", type=str, default='all',
                    help="Comma-separated list of models to train, e.g. 'rf,xgb,cnn,lstm,gru' or 'all'")
parser.add_argument("-f", "--folds", type=int, default=10,
                    help="Number of cross-validation folds (default: 10)")
parser.add_argument("-t", "--test_size", type=float, default=0.2,
                    help="Test set size for validation (default: 0.2)")
parser.add_argument("-e", "--epochs", type=int, default=100,
                    help="Maximum epochs for DL models (default: 100)")
parser.add_argument("-b", "--batch_size", type=int, default=32,
                    help="Batch size for DL models (default: 32)")
parser.add_argument("-p", "--patience", type=int, default=10,
                    help="Patience for early stopping (default: 10)")
parser.add_argument("--feature_selection", action="store_true",
                    help="Perform feature selection (default: False)")

args = parser.parse_args()

# Create output directory
try:
    os.makedirs(args.output)
except FileExistsError:
    overwrite = input(f"Directory {args.output} already exists. Overwrite? (y/n): ")
    if overwrite.lower() == 'y':
        import shutil
        shutil.rmtree(args.output)
        os.makedirs(args.output)
    elif overwrite.lower() == 'n':
        args.output = input("Enter new output directory name: ")
        os.makedirs(args.output)
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)

# Setup logging
log_file = open(os.path.join(args.output, 'log.txt'), 'w')
def log(message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] {message}"
    print(log_message)
    log_file.write(log_message + "\n")
    log_file.flush()

log(f"Script started: {sys.argv[0]}")
log(f"Arguments: {args}")

# Dataset paths - update with your actual dataset paths
DATASET_PATHS = {
    'cui': '../0_Datasets/E18_Cui.csv', 
    'wang': '../0_Datasets/Wang_dataset.csv',
    'rousset': '../0_Datasets/E75_Rousset.csv'
}

# Function to encode DNA sequences
def encode_sequence(sequence):
    """One-hot encode a DNA sequence."""
    mapping = {'A': [1, 0, 0, 0], 
               'C': [0, 1, 0, 0], 
               'G': [0, 0, 1, 0], 
               'T': [0, 0, 0, 1],
               'N': [0.25, 0.25, 0.25, 0.25]}  # Handle N bases
    
    encoded = np.zeros((len(sequence), 4))
    for i, nucleotide in enumerate(sequence.upper()):
        if nucleotide in mapping:
            encoded[i] = mapping[nucleotide]
        else:
            encoded[i] = mapping['N']  # Unknown nucleotides treated as N
    
    return encoded

# Calculate position-specific nucleotide frequencies
def position_features(sequence):
    """Extract position-specific nucleotide features."""
    sequence = sequence.upper()
    features = []
    
    # Count nucleotides at each position
    for pos in range(len(sequence)):
        for nt in 'ACGT':
            features.append(1 if sequence[pos] == nt else 0)
    
    return features

# Calculate GC content in different regions
def gc_features(sequence):
    """Calculate GC content features."""
    sequence = sequence.upper()
    total_gc = sequence.count('G') + sequence.count('C')
    gc_content = total_gc / len(sequence) if len(sequence) > 0 else 0
    
    # GC content in seed region (last 10 bp)
    seed = sequence[-10:]
    seed_gc = seed.count('G') + seed.count('C')
    seed_gc_content = seed_gc / len(seed) if len(seed) > 0 else 0
    
    # GC content in PAM-proximal region (last 5 bp)
    pam_proximal = sequence[-5:]
    pam_proximal_gc = pam_proximal.count('G') + pam_proximal.count('C')
    pam_proximal_gc_content = pam_proximal_gc / len(pam_proximal) if len(pam_proximal) > 0 else 0
    
    # GC content in PAM-distal region (first 5 bp)
    pam_distal = sequence[:5]
    pam_distal_gc = pam_distal.count('G') + pam_distal.count('C')
    pam_distal_gc_content = pam_distal_gc / len(pam_distal) if len(pam_distal) > 0 else 0
    
    return [gc_content, seed_gc_content, pam_proximal_gc_content, pam_distal_gc_content]

# Calculate thermodynamic features (simple approximation)
def thermo_features(sequence):
    """Calculate simple thermodynamic features."""
    sequence = sequence.upper()
    # Count dinucleotides
    dinucleotides = {}
    for nt1 in 'ACGT':
        for nt2 in 'ACGT':
            dinucleotides[nt1+nt2] = 0
    
    for i in range(len(sequence)-1):
        di = sequence[i:i+2]
        if di in dinucleotides:
            dinucleotides[di] += 1
    
    # Approximate melting temperature based on GC content
    gc_content = (sequence.count('G') + sequence.count('C')) / len(sequence)
    approx_tm = 64.9 + 41 * (gc_content - 16.4) / len(sequence)
    
    # Homopolymer runs
    max_run = 1
    current_run = 1
    for i in range(1, len(sequence)):
        if sequence[i] == sequence[i-1]:
            current_run += 1
        else:
            max_run = max(max_run, current_run)
            current_run = 1
    max_run = max(max_run, current_run)
    
    return [approx_tm, max_run] + list(dinucleotides.values())

# Process sequence to extract features
def extract_features(sequence, include_one_hot=True):
    """Extract all features from a sequence."""
    features = []
    
    # One-hot encoding (flatten)
    if include_one_hot:
        one_hot = encode_sequence(sequence)
        features.extend(one_hot.flatten())
    
    # Position features
    pos_feat = position_features(sequence)
    features.extend(pos_feat)
    
    # GC content features
    gc_feat = gc_features(sequence)
    features.extend(gc_feat)
    
    # Thermodynamic features
    thermo_feat = thermo_features(sequence)
    features.extend(thermo_feat)
    
    return np.array(features)


from concurrent.futures import ProcessPoolExecutor

def extract_features_parallel(sequences, n_jobs=-1):
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        features = list(executor.map(extract_features, sequences))
    return np.array(features)

# Load and preprocess datasets
def load_datasets(dataset_names):
    """Load and preprocess specified datasets."""
    if dataset_names == 'all':
        dataset_names = list(DATASET_PATHS.keys())
    else:
        dataset_names = dataset_names.split(',')
    
    all_data = []
    log(f"Loading datasets: {', '.join(dataset_names)}")
    
    for name in dataset_names:
        if name not in DATASET_PATHS:
            log(f"Warning: Dataset '{name}' not found, skipping.")
            continue
        
        try:
            # Load dataset with tab separator
            df = pd.read_csv(DATASET_PATHS[name], sep='\t')
            df['dataset'] = name
            
            # Standardize column names across datasets
            required_cols = ['sequence', 'efficiency']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                # Try to map columns
                # In the load_datasets function, find the col_mappings part and update it
                col_mappings = {
                    'sequence': ['sequence', 'sgRNA', 'guide', 'spacer', 'target'],
                    'efficiency': ['efficiency', 'activity', 'score', 'cutting_efficiency', 'indel_frequency', 'log2FC']
                }
                
                for req_col in missing_cols:
                    for alt_col in col_mappings[req_col]:
                        if alt_col in df.columns:
                            df[req_col] = df[alt_col]
                            break
            
            # Check if we have the required columns now
            if not all(col in df.columns for col in required_cols):
                log(f"Error: Could not find required columns in {name} dataset")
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
            log(f"  Loaded {name} dataset: {len(df)} entries")
            
        except Exception as e:
            log(f"Error loading {name} dataset: {str(e)}")
    
    if not all_data:
        log("Error: No valid datasets were loaded")
        sys.exit(1)
    
    # Combine all datasets
    combined_df = pd.concat(all_data, ignore_index=True)
    log(f"Combined dataset: {len(combined_df)} entries")
    
    return combined_df

# Process the data to extract features
def prepare_data(df):
    """Process the data and extract features."""
    log("Extracting features from sequences...")
    
    # Extract features for each sequence
    X = []
    y = []
    dataset_labels = []
    sequences = []
    
    for idx, row in df.iterrows():
        sequence = row['sequence'].upper()
        if len(sequence) < 10:  # Skip very short sequences
            continue
            
        try:
            features = extract_features(sequence)
            X.append(features)
            y.append(row['efficiency'])
            dataset_labels.append(row['dataset'])
            sequences.append(sequence)
            
            if (idx + 1) % 1000 == 0:
                log(f"  Processed {idx + 1} sequences")
        except Exception as e:
            log(f"Error processing sequence {idx}: {str(e)}")
    
    X = np.array(X)
    y = np.array(y)
    
    # Create metadata DataFrame
    metadata = pd.DataFrame({
        'sequence': sequences,
        'efficiency': y,
        'dataset': dataset_labels
    })
    
    log(f"Feature extraction complete. X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y, metadata

# Create PyTorch Dataset
class CRISPRDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = X
        self.y = y
        self.transform = transform
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        features = self.X[idx]
        if self.transform:
            features = self.transform(features)
        
        return torch.tensor(features, dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.float32)
    

# Define PyTorch Lightning model classes
class CNN(pl.LightningModule):
    def __init__(self, input_dim):
        super(CNN, self).__init__()
        self.save_hyperparameters()
        
        # Reshape features for 1D CNN (assume we know the sequence length)
        seq_len = 20  # Typical CRISPR guide is 20bp
        feature_dim = input_dim // seq_len if input_dim % seq_len == 0 else 4
        self.reshape_dim = (seq_len, feature_dim)
        
        # 1D CNN layers
        self.conv1 = nn.Conv1d(feature_dim, 64, kernel_size=3, padding=1)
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
        # Handle variable input sizes
        batch_size = x.size(0)
        if x.dim() == 2:
            # Try to reshape but handle varying input sizes
            try:
                x = x.reshape(batch_size, self.reshape_dim[1], self.reshape_dim[0])
            except:
                # If reshape fails, adapt the input
                x = x[:, :self.reshape_dim[0]*self.reshape_dim[1]]
                x = x.reshape(batch_size, self.reshape_dim[1], self.reshape_dim[0])
        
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

class LSTM(pl.LightningModule):
    def __init__(self, input_dim):
        super(LSTM, self).__init__()
        self.save_hyperparameters()
        
        # Reshape features for sequence input
        seq_len = 20  # Typical CRISPR guide
        feature_dim = input_dim // seq_len if input_dim % seq_len == 0 else 4
        self.reshape_dim = (seq_len, feature_dim)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=feature_dim,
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
        if x.dim() == 2:
            # Try to reshape but handle varying input sizes
            try:
                x = x.reshape(batch_size, self.reshape_dim[0], self.reshape_dim[1])
            except:
                # If reshape fails, adapt the input
                x = x[:, :self.reshape_dim[0]*self.reshape_dim[1]]
                x = x.reshape(batch_size, self.reshape_dim[0], self.reshape_dim[1])
        
        # LSTM layer
        lstm_out, _ = self.lstm(x)
        
        # Get the output from the last time step
        lstm_out = lstm_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x.squeeze(1)
    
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

class GRU(pl.LightningModule):
    def __init__(self, input_dim):
        super(GRU, self).__init__()
        self.save_hyperparameters()
        
        # Reshape features for sequence input
        seq_len = 20  # Typical CRISPR guide
        feature_dim = input_dim // seq_len if input_dim % seq_len == 0 else 4
        self.reshape_dim = (seq_len, feature_dim)
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=feature_dim,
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
        if x.dim() == 2:
            # Try to reshape but handle varying input sizes
            try:
                x = x.reshape(batch_size, self.reshape_dim[0], self.reshape_dim[1])
            except:
                # If reshape fails, adapt the input
                x = x[:, :self.reshape_dim[0]*self.reshape_dim[1]]
                x = x.reshape(batch_size, self.reshape_dim[0], self.reshape_dim[1])
        
        # GRU layer
        gru_out, _ = self.gru(x)
        
        # Get the output from the last time step
        gru_out = gru_out[:, -1, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(gru_out))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x.squeeze(1)
    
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

# Function to train all models and evaluate performance
def train_and_evaluate_models(X, y, metadata):
    """Train and evaluate all models."""
    # Define all available models
    all_models = {
        'rf': ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
        'svr': ('Support Vector Regression', SVR(kernel='rbf', C=1.0, epsilon=0.1, cache_size=2000)),
        'xgb': ('XGBoost', xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
        'lgbm': ('LightGBM', LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42)),
        'cnn': ('Convolutional Neural Network', 'cnn'),
        'lstm': ('LSTM', 'lstm'),
        'gru': ('GRU', 'gru')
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
    
    # Create unique identifiers for each sequence
    guide_ids = np.arange(len(y))
    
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
    for fold, (train_idx, test_idx) in enumerate(kf.split(guide_ids)):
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
        
        # Train and evaluate each model
        for model_name in selected_models:
            model_label, model = all_models[model_name]
            log(f"  Training {model_label}...")
            
            try:
                if model_name in ['rf', 'svr', 'xgb', 'lgbm']:
                    # Train standard ML model
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    
                    # Save model
                    model_file = os.path.join(args.output, f"{model_name}_fold{fold}.pkl")
                    with open(model_file, 'wb') as f:
                        pickle.dump(model, f)
                    
                    # Feature importance for tree-based models
                    if model_name in ['rf', 'xgb', 'lgbm'] and fold == 0:
                        try:
                            plt.figure(figsize=(10, 8))
                            if model_name == 'rf':
                                importances = model.feature_importances_
                                indices = np.argsort(importances)[-20:]  # Top 20 features
                                plt.barh(range(20), importances[indices])
                                plt.yticks(range(20), [f"Feature {i}" for i in indices])
                            elif model_name == 'xgb':
                                xgb.plot_importance(model, max_num_features=20, importance_type='gain', ax=plt.gca())
                            elif model_name == 'lgbm':
                                # Fix for LightGBM
                                importances = model.feature_importances_
                                indices = np.argsort(importances)[-20:]  # Top 20 features
                                plt.barh(range(20), importances[indices])
                                plt.yticks(range(20), [f"Feature {i}" for i in indices])
                            
                            plt.title(f"Feature Importance - {model_label}")
                            plt.tight_layout()
                            plt.savefig(os.path.join(args.output, f"{model_name}_importance.png"))
                            plt.close()
                        except Exception as e:
                            log(f"    Warning: Could not plot feature importance: {str(e)}")
                
                else:  # DL models (CNN, LSTM, GRU)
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
                    if model_name == 'cnn':
                        model = CNN(input_dim)
                    elif model_name == 'lstm':
                        model = LSTM(input_dim)
                    elif model_name == 'gru':
                        model = GRU(input_dim)
                    
                    # Train model
                    # Train model
                     # Update this code block
                    trainer = pl.Trainer(
                        max_epochs=args.epochs,
                        callbacks=[early_stop, checkpoint_callback],
                        logger=logger,
                        log_every_n_steps=10,
                        enable_progress_bar=True,
                        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
                        devices=1 if torch.cuda.is_available() else None
                    )
                    
                    trainer.fit(model, train_loader, val_loader)
                    
                    # Load best model for evaluation
                    best_model_path = checkpoint_callback.best_model_path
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
                
                # Plot predictions vs actual for fold 0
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

# Feature selection function
def perform_feature_selection(X, y):
    """Perform feature selection using various methods."""
    log("Performing feature selection...")
    
    # Basic correlation-based selection
    correlations = []
    for i in range(X.shape[1]):
        corr, _ = pearsonr(X[:, i], y)
        correlations.append((i, abs(corr)))
    
    # Sort features by correlation
    correlations.sort(key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in correlations[:100]]  # Top 100 features
    
    # Create dataset with selected features
    X_selected = X[:, top_features]
    
    log(f"Selected {len(top_features)} features based on correlation")
    
    # Random Forest feature importance
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    rf_top_features = indices[:100]  # Top 100 features
    
    # Create dataset with RF-selected features
    X_rf_selected = X[:, rf_top_features]
    
    log(f"Selected {len(rf_top_features)} features based on Random Forest importance")
    
    # Plot top 20 features
    plt.figure(figsize=(10, 8))
    plt.barh(range(20), importances[indices[:20]])
    plt.yticks(range(20), [f"Feature {i}" for i in indices[:20]])
    plt.title("Top 20 Features - Random Forest Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "feature_importance.png"))
    plt.close()
    
    # Try feature selection with SHAP values for XGBoost
    try:
        log("Calculating SHAP values for feature selection...")
        model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        model.fit(X, y)
        
        # Calculate SHAP values on a subset of the data (to speed up computation)
        sample_size = min(1000, X.shape[0])
        sample_idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X_sample = X[sample_idx]
        
        explainer = shap.Explainer(model)
        shap_values = explainer(X_sample)
        
        # Get global feature importance
        shap_importance = np.abs(shap_values.values).mean(0)
        shap_indices = np.argsort(shap_importance)[::-1]
        shap_top_features = shap_indices[:100]  # Top 100 features
        
        # Create dataset with SHAP-selected features
        X_shap_selected = X[:, shap_top_features]
        
        log(f"Selected {len(shap_top_features)} features based on SHAP values")
        
        # Plot SHAP summary
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(args.output, "shap_importance.png"))
        plt.close()
        
        return {
            'correlation': (X_selected, top_features),
            'random_forest': (X_rf_selected, rf_top_features),
            'shap': (X_shap_selected, shap_top_features)
        }
        
    except Exception as e:
        log(f"Error calculating SHAP values: {str(e)}")
        
        return {
            'correlation': (X_selected, top_features),
            'random_forest': (X_rf_selected, rf_top_features)
        }

# Main function
def main():
    # Load datasets
    data = load_datasets(args.datasets)
    
    # Process data
    X, y, metadata = prepare_data(data)
    
    # Feature selection if requested
    if args.feature_selection:
        feature_sets = perform_feature_selection(X, y)
        
        # Compare models with different feature sets
        for method, (X_selected, _) in feature_sets.items():
            log(f"\nTraining models with {method}-selected features...")
            results_df, avg_results = train_and_evaluate_models(X_selected, y, metadata)
            
            # Save results with feature selection method indicator
            results_file = os.path.join(args.output, f"model_comparison_results_{method}.csv")
            results_df.to_csv(results_file, index=False)
            
            avg_results_file = os.path.join(args.output, f"avg_results_{method}.csv")
            avg_results.to_csv(avg_results_file, index=False)
    else:
        # Train and evaluate models with all features
        results_df, avg_results = train_and_evaluate_models(X, y, metadata)
        
        # Save average results
        avg_results_file = os.path.join(args.output, "avg_results.csv")
        avg_results.to_csv(avg_results_file, index=False)
    
    # Save metadata
    metadata_file = os.path.join(args.output, "metadata.csv")
    metadata.to_csv(metadata_file, index=False)
    
    # Script execution time
    elapsed_time = time.time() - start_time
    log(f"\nScript execution completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    # Close log file
    log_file.close()

if __name__ == "__main__":
    main()