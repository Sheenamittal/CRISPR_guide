#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISPR-Cas9 gRNA Efficiency Predictor and Generator
- Processes FASTA input files to generate potential gRNAs
- Customizable gRNA length
- Trains and applies prediction models
- Predicts efficiency scores for each gRNA
- Outputs results to CSV
"""
import pandas as pd
import numpy as np
from Bio.Seq import Seq
from Bio import SeqIO
import re
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
import xgboost as xgb
import pickle
import argparse
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import os
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# --- Helper Functions ---
def calculate_deltaG(grna_seq: str, target_seq: str) -> float:
    """Calculate binding energy (delta G) between gRNA and target sequence"""
    # Simplified implementation - in a real scenario, use a more sophisticated approach
    # Base pairing energies (simplified)
    pair_energies = {
        'AU': -0.9, 'UA': -0.9,
        'GC': -2.1, 'CG': -2.1,
        'GU': -0.5, 'UG': -0.5
    }
    
    # Convert DNA to RNA
    grna_rna = grna_seq.replace('T', 'U')
    target_rna = target_seq.replace('T', 'U')
    
    # Calculate binding energy
    energy = 0
    for i in range(min(len(grna_rna), len(target_rna))):
        pair = grna_rna[i] + target_rna[i]
        if pair in pair_energies:
            energy += pair_energies[pair]
    
    return energy

def calculate_hairpin(grna_seq: str) -> float:
    """Estimate potential for hairpin formation in gRNA"""
    # Simplified implementation
    # Check for complementary regions
    score = 0
    seq_rna = grna_seq.replace('T', 'U')
    
    # Check for complementary regions with at least 4 bp
    for i in range(len(seq_rna) - 4):
        for j in range(i + 4, len(seq_rna) - 3):
            # Take subsequences
            seq1 = seq_rna[i:i+4]
            seq2 = seq_rna[j:j+4]
            # Convert seq2 to its complement and reverse it
            comp_map = {'A': 'U', 'U': 'A', 'G': 'C', 'C': 'G'}
            seq2_comp = ''.join([comp_map.get(base, base) for base in seq2[::-1]])
            
            # Check for complementarity
            if seq1 == seq2_comp:
                score += 1
    
    return score

def calculate_self_complementarity(seq: str) -> float:
    """Calculate self-complementarity score for a sequence"""
    rev_comp = str(Seq(seq).reverse_complement())
    score = 0
    
    for i in range(len(seq) - 2):
        for j in range(3, min(8, len(seq) - i)):
            if seq[i:i+j] in rev_comp:
                score += j * j  # Square the length to weigh longer complementary regions more
    
    return score

# --- Feature Engineering ---
def calculate_features(grna_seq: str, target_seq: str, target_genome: str = None) -> dict:
    """
    Calculate comprehensive features for gRNA efficiency prediction
    
    Args:
        grna_seq: gRNA sequence
        target_seq: Target DNA sequence
        target_genome: Surrounding genomic context (optional)
    """
    features = {}
    
    # Normalize sequence lengths - handle variable length inputs
    grna_seq = grna_seq.upper()
    target_seq = target_seq.upper()
    
    # 1. GC content features
    gc = (grna_seq.count('G') + grna_seq.count('C')) / len(grna_seq)
    features['GC_content'] = gc
    
    # GC content in different regions
    window_size = min(4, len(grna_seq) // 3)
    for i in range(0, len(grna_seq), window_size):
        window = grna_seq[i:i+window_size]
        if window:  # Ensure window isn't empty
            features[f'GC_window_{i+1}_{min(i+window_size, len(grna_seq))}'] = (window.count('G') + window.count('C')) / len(window)
    
    # 2. Position-specific nucleotide features
    for i in range(len(grna_seq)):
        for nuc in "ACGT":
            features[f'pos_{i+1}_{nuc}'] = 1 if i < len(grna_seq) and grna_seq[i] == nuc else 0
    
    # 3. Dinucleotide composition
    for i in range(len(grna_seq) - 1):
        dimer = grna_seq[i:i+2]
        features[f'dimer_{dimer}'] = features.get(f'dimer_{dimer}', 0) + 1
    
    # 4. Thermodynamic features
    features['deltaG'] = calculate_deltaG(grna_seq, target_seq)
    
    # 5. Sequence motifs
    features['GG_dimer'] = grna_seq.count('GG') / max(1, len(grna_seq) - 1)
    features['CC_dimer'] = grna_seq.count('CC') / max(1, len(grna_seq) - 1)
    features['AA_dimer'] = grna_seq.count('AA') / max(1, len(grna_seq) - 1)
    features['TT_dimer'] = grna_seq.count('TT') / max(1, len(grna_seq) - 1)
    
    # Common motifs
    motifs = ['GCC', 'CGG', 'AAA', 'TTT', 'GGG', 'CCC']
    for motif in motifs:
        features[f'{motif}_count'] = grna_seq.count(motif)
    
    # 6. Secondary structure estimation
    features['hairpin_score'] = calculate_hairpin(grna_seq)
    features['self_complementarity'] = calculate_self_complementarity(grna_seq)
    
    # 7. Position-specific importance
    # Seed region (8 bp at 3' end of gRNA) GC content
    seed_region = grna_seq[-8:] if len(grna_seq) >= 8 else grna_seq
    features['seed_GC'] = (seed_region.count('G') + seed_region.count('C')) / len(seed_region)
    
    # PAM proximal nucleotides
    if len(grna_seq) >= 3:
        features['PAM_minus_1'] = 1 if grna_seq[-1] == 'G' else 0
        features['PAM_minus_2'] = 1 if grna_seq[-2] == 'G' else 0
        features['PAM_minus_3'] = 1 if grna_seq[-3] == 'G' else 0
    
    # 8. Homopolymer runs
    for nuc in "ACGT":
        max_run = 0
        current_run = 0
        for base in grna_seq:
            if base == nuc:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0
        features[f'max_{nuc}_run'] = max_run
    
    return features

# --- gRNA Generation ---
def find_grnas(sequence: str, pam_pattern: str = 'NGG', grna_length: int = 20) -> list:
    """
    Find potential gRNA target sites in a given sequence
    
    Args:
        sequence: DNA sequence to search for gRNA sites
        pam_pattern: PAM motif (default: NGG for SpCas9)
        grna_length: Length of gRNA (default: 20)
    
    Returns:
        List of dictionaries containing potential gRNA info
    """
    # Convert PAM pattern to regex
    pam_regex = pam_pattern.replace('N', '.')
    
    grnas = []
    
    # Search forward strand
    for match in re.finditer(f'(?=(.{{{grna_length}}}{pam_regex}))', sequence):
        start = match.start()
        grna_seq = sequence[start:start+grna_length]
        pam_seq = sequence[start+grna_length:start+grna_length+len(pam_pattern)]
        
        # Ensure we have a valid gRNA (no N or invalid bases)
        if len(grna_seq) == grna_length and len(pam_seq) == len(pam_pattern) and 'N' not in grna_seq and all(base in 'ACGT' for base in grna_seq):
            # Get some surrounding context if possible
            context_start = max(0, start - 10)
            context_end = min(len(sequence), start + grna_length + len(pam_pattern) + 10)
            context = sequence[context_start:context_end]
            
            grnas.append({
                'grna_seq': grna_seq,
                'pam': pam_seq,
                'strand': '+',
                'start': start + 1,  # 1-based indexing
                'end': start + grna_length,
                'target_seq': grna_seq,  # For feature calculation
                'context': context
            })
    
    # Search reverse strand
    rev_comp = str(Seq(sequence).reverse_complement())
    for match in re.finditer(f'(?=(.{{{grna_length}}}{pam_regex}))', rev_comp):
        start = match.start()
        grna_seq = rev_comp[start:start+grna_length]
        pam_seq = rev_comp[start+grna_length:start+grna_length+len(pam_pattern)]
        
        # Calculate position in original sequence (reversed)
        orig_start = len(sequence) - (start + grna_length)
        
        # Ensure we have a valid gRNA (no N or invalid bases)
        if len(grna_seq) == grna_length and len(pam_seq) == len(pam_pattern) and 'N' not in grna_seq and all(base in 'ACGT' for base in grna_seq):
            # Get some surrounding context if possible
            context_start = max(0, start - 10)
            context_end = min(len(rev_comp), start + grna_length + len(pam_pattern) + 10)
            context = rev_comp[context_start:context_end]
            
            grnas.append({
                'grna_seq': grna_seq,
                'pam': pam_seq,
                'strand': '-',
                'start': orig_start + 1,  # 1-based indexing
                'end': orig_start + grna_length,
                'target_seq': grna_seq,  # For feature calculation
                'context': context
            })
    
    return grnas
def predict_grna_efficiency(grna_seq, context_seq=None):
    """
    Predict gRNA efficiency using a simplified rule-based approach
    based on the principles from Rule Set 2 (Doench et al.)
    
    Args:
        grna_seq: 20nt gRNA sequence (without PAM)
        context_seq: Broader context sequence (optional)
        
    Returns:
        Efficiency score between 0 and 1
    """
    # Ensure uppercase
    grna_seq = grna_seq.upper()
    
    # Initialize base score
    score = 0.6  # Start with a middle score
    
    # --- Position-specific rules ---
    
    # Preference for G at position 20 (PAM-proximal)
    if len(grna_seq) >= 1 and grna_seq[-1] == 'G':
        score += 0.05
    
    # Preference for G at position 19
    if len(grna_seq) >= 2 and grna_seq[-2] == 'G':
        score += 0.05
        
    # Avoid T at position 4
    if len(grna_seq) >= 17 and grna_seq[-17] == 'T':
        score -= 0.1
    
    # --- Composition-based rules ---
    
    # GC content (optimal around 40-60%)
    gc_content = (grna_seq.count('G') + grna_seq.count('C')) / len(grna_seq)
    if 0.4 <= gc_content <= 0.6:
        score += 0.1
    elif gc_content < 0.3 or gc_content > 0.7:
        score -= 0.2
    
    # Avoid poly-T (can terminate RNA Pol III transcription)
    if 'TTTT' in grna_seq:
        score -= 0.2
    
    # Avoid poly-C or poly-G stretches (can form secondary structures)
    if 'GGGG' in grna_seq or 'CCCC' in grna_seq:
        score -= 0.1
    
    # --- Seed region importance (8bp proximal to PAM) ---
    seed_region = grna_seq[-8:]
    seed_gc = (seed_region.count('G') + seed_region.count('C')) / 8
    
    # Optimal seed GC between 30-70%
    if 0.3 <= seed_gc <= 0.7:
        score += 0.1
    
    # --- Terminal nucleotides ---
    # Preference for C at 5' end
    if grna_seq[0] == 'C':
        score += 0.05
    
    # Avoid C at 3' end (PAM-proximal)
    if grna_seq[-1] == 'C':
        score -= 0.05
    
    # --- Ensure score is between 0 and 1 ---
    score = max(0, min(1, score))
    
    return score

# --- Model Training ---
def train_model(X: pd.DataFrame, y: pd.Series, model_type: str = 'xgboost', hyperparameter_tuning: bool = False) -> tuple:
    """
    Train efficiency prediction model
    
    Args:
        X: Feature DataFrame
        y: Target values
        model_type: Type of model to train ('xgboost' or 'random_forest')
        hyperparameter_tuning: Whether to perform grid search for hyperparameters
    
    Returns:
        Tuple of (trained model, feature importances)
    """
    print(f"Training {model_type} model...")
    
    if model_type == 'xgboost':
        if hyperparameter_tuning:
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            }
            
            # Base model
            base_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
            
            # Grid search
            print("Performing hyperparameter tuning (this may take a while)...")
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                verbose=1,
                n_jobs=-1
            )
            
            grid_search.fit(X, y)
            
            # Best model
            model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters
            params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'reg:squarederror',
                'random_state': 42
            }
            
            model = xgb.XGBRegressor(**params)
            model.fit(X, y)
        
        # Get feature importances
        importances = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
    elif model_type == 'random_forest':
        if hyperparameter_tuning:
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            # Base model
            base_model = RandomForestRegressor(random_state=42)
            
            # Grid search
            print("Performing hyperparameter tuning (this may take a while)...")
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                verbose=1,
                n_jobs=-1
            )
            
            grid_search.fit(X, y)
            
            # Best model
            model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters
            params = {
                'n_estimators': 200,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': 42
            }
            
            model = RandomForestRegressor(**params)
            model.fit(X, y)
        
        # Get feature importances
        importances = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return model, importances

def save_feature_importance_plot(importances: pd.DataFrame, output_file: str):
    """Save feature importance plot to file"""
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importances.head(20))
    plt.title('Top 20 Feature Importances')
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Feature importance plot saved to {output_file}")

# --- FASTA Processing ---
def process_fasta(fasta_file: str, output_csv: str, model_file: str = None, grna_length: int = 20, pam: str = 'NGG'):
    """
    Process FASTA file to find gRNAs and predict their efficiency
    
    Args:
        fasta_file: Path to input FASTA file
        output_csv: Path to output CSV file
        model_file: Path to pre-trained model (optional)
        grna_length: Length of gRNA to generate
        pam: PAM sequence to target
    """
    print(f"Processing FASTA file: {fasta_file}")
    print(f"Searching for gRNAs of length {grna_length} with PAM: {pam}")
    
    # Load sequences from FASTA file
    sequences = {}
    for record in SeqIO.parse(fasta_file, "fasta"):
        sequences[record.id] = str(record.seq).upper()
    
    print(f"Loaded {len(sequences)} sequences from FASTA file")
    
    all_grnas = []
    
    # Find gRNAs for each sequence
    for seq_id, sequence in sequences.items():
        print(f"Finding gRNAs in sequence: {seq_id}")
        grnas = find_grnas(sequence, pam_pattern=pam, grna_length=grna_length)
        for grna in grnas:
            grna['sequence_id'] = seq_id
            all_grnas.append(grna)
    
    print(f"Found {len(all_grnas)} potential gRNAs")
    
    # Create DataFrame
    df = pd.DataFrame(all_grnas)
    
    # If model file is provided, predict efficiency using the model
    if model_file and os.path.exists(model_file):
        try:
            print(f"Loading prediction model from {model_file}")
            # Load model
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
                model = model_data['model']
                feature_list = model_data['features']
                scaler = model_data.get('scaler')
            
            print("Calculating features for prediction...")
            # Calculate features for prediction
            features = []
            for _, row in df.iterrows():
                feats = calculate_features(row['grna_seq'], row['target_seq'])
                features.append(feats)
            
            features_df = pd.DataFrame(features).fillna(0)
            
            # Ensure all expected features are present
            for col in feature_list:
                if col not in features_df.columns:
                    features_df[col] = 0
            
            # Reorder columns to match training data
            X_pred = pd.DataFrame()
            for col in feature_list:
                if col in features_df.columns:
                    X_pred[col] = features_df[col]
                else:
                    X_pred[col] = 0
            
            # Scale features if needed
            if scaler:
                X_pred = pd.DataFrame(
                    scaler.transform(X_pred),
                    columns=X_pred.columns
                )
            
            print("Predicting efficiency scores using trained model...")
            # Predict efficiency
            df['predicted_efficiency'] = model.predict(X_pred)
            
        except Exception as e:
            print(f"Warning: Could not use model for efficiency prediction: {e}")
            print("Falling back to rule-based efficiency scoring...")
            df['predicted_efficiency'] = df['grna_seq'].apply(predict_grna_efficiency)
    else:
        # No model provided, use the rule-based efficiency scoring
        print("No model provided. Using rule-based efficiency scoring...")
        df['predicted_efficiency'] = df['grna_seq'].apply(predict_grna_efficiency)
    
    # Sort by predicted efficiency
    df = df.sort_values('predicted_efficiency', ascending=False)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"Generated {len(df)} potential gRNAs. Results saved to {output_csv}")
    
def extract_gene_and_find_grnas(fasta_file: str, gene_id: str, output_csv: str, grna_length: int = 20, pam: str = 'NGG'):
    """
    Extract a specific gene from a genome FASTA and find gRNAs for it
    
    Args:
        fasta_file: Path to genome FASTA file
        gene_id: Identifier of the gene to target
        output_csv: Path to output CSV file
        grna_length: Length of gRNA to generate
        pam: PAM sequence to target
    """
    print(f"Searching for gene {gene_id} in FASTA file: {fasta_file}")
    
    gene_sequence = None
    gene_record = None
    
    # Try to find the gene in the FASTA file
    for record in SeqIO.parse(fasta_file, "fasta"):
        if gene_id in record.id or gene_id in record.description:
            gene_sequence = str(record.seq).upper()
            gene_record = record
            break
    
    if not gene_sequence:
        print(f"Error: Gene {gene_id} not found in {fasta_file}")
        return
    
    print(f"Found gene {gene_id}: {gene_record.description}")
    print(f"Sequence length: {len(gene_sequence)} bp")
    
    # Find gRNAs in the gene
    grnas = find_grnas(gene_sequence, pam_pattern=pam, grna_length=grna_length)
    
    if not grnas:
        print(f"No gRNAs found for gene {gene_id} with PAM {pam}")
        return
    
    print(f"Found {len(grnas)} potential gRNAs for gene {gene_id}")
    
    # Add gene information
    for grna in grnas:
        grna['gene_id'] = gene_id
        grna['gene_description'] = gene_record.description
    
    # Create DataFrame
    df = pd.DataFrame(grnas)
    
    # Add efficiency scores using rule-based prediction
    df['predicted_efficiency'] = df['grna_seq'].apply(predict_grna_efficiency)
    
    # Sort by predicted efficiency
    df = df.sort_values('predicted_efficiency', ascending=False)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"Generated {len(df)} potential gRNAs for gene {gene_id}. Results saved to {output_csv}")
    
    # Return top 5 gRNAs
    print("\nTop 5 predicted gRNAs:")
    for i, (_, row) in enumerate(df.head(5).iterrows()):
        print(f"{i+1}. {row['grna_seq']}-{row['pam']} (Efficiency: {row['predicted_efficiency']:.3f}, Position: {row['start']}-{row['end']}, Strand: {row['strand']})")

# --- Evaluate Model ---
def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    preds = model.predict(X_test)
    
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    print(f"Model Evaluation Metrics:")
    print(f"  R² Score: {r2:.3f}")
    print(f"  RMSE: {rmse:.3f}")
    
    # Create evaluation plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, preds, alpha=0.5)
    
    # Add perfect prediction line
    min_val = min(min(y_test), min(preds))
    max_val = max(max(y_test), max(preds))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel('Actual Efficiency')
    plt.ylabel('Predicted Efficiency')
    plt.title('Model Prediction Performance')
    plt.grid(True, alpha=0.3)
    
    return r2, rmse, plt.gcf()

# --- Main Workflow ---
def main():
    parser = argparse.ArgumentParser(description='CRISPR-Cas9 gRNA generator and efficiency predictor')
    
    # Create subparsers for different modes
    subparsers = parser.add_subparsers(dest='mode', help='Operating mode')
    
    # Training mode parser
    train_parser = subparsers.add_parser('train', help='Train efficiency prediction model')
    train_parser.add_argument("training_data", help="CSV file with gRNA sequences and efficiency scores")
    train_parser.add_argument("-o", "--output", default="cas9_model.pkl", help="Output model file")
    train_parser.add_argument("--model-type", choices=['xgboost', 'random_forest'], default='xgboost', 
                             help="Type of model to train (default: xgboost)")
    train_parser.add_argument("--tune", action='store_true', help="Perform hyperparameter tuning")
    train_parser.add_argument("--plot", action='store_true', help="Generate feature importance and evaluation plots")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Test set size (default: 0.2)")
    
    # gRNA generation parser
    grna_parser = subparsers.add_parser('generate', help='Generate gRNAs from FASTA file')
    grna_parser.add_argument("fasta_file", help="FASTA file with target sequences")
    grna_parser.add_argument("-o", "--output", default="grnas.csv", help="Output CSV file")
    grna_parser.add_argument("-m", "--model", help="Model file for efficiency prediction (optional)")
    grna_parser.add_argument("--length", type=int, default=20, help="gRNA length (default: 20)")
    grna_parser.add_argument("--pam", default="NGG", help="PAM sequence (default: NGG)")
    
    # Gene-specific gRNA parser
    gene_parser = subparsers.add_parser('gene', help='Find gRNAs for a specific gene')
    gene_parser.add_argument("fasta_file", help="Genome FASTA file")
    gene_parser.add_argument("gene_id", help="Gene identifier or name to search for")
    gene_parser.add_argument("-o", "--output", default="gene_grnas.csv", help="Output CSV file")
    gene_parser.add_argument("--length", type=int, default=20, help="gRNA length (default: 20)")
    gene_parser.add_argument("--pam", default="NGG", help="PAM sequence (default: NGG)")
    
    args = parser.parse_args()
    
    # Execute based on mode
    if args.mode == 'train':
        print(f"Loading training data from {args.training_data}")
        # Load and preprocess data
        df = pd.read_csv(args.training_data)
        
        # Check required columns
        required_cols = ['grna_seq', 'target_seq', 'efficiency']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Error: Missing required columns in training data: {', '.join(missing_cols)}")
            print(f"Required columns: {', '.join(required_cols)}")
            return
        
        print(f"Loaded {len(df)} training examples")
        print("Calculating features...")
        
        # Calculate features for each gRNA
        X = []
        y = df['efficiency'].values
        
        for _, row in df.iterrows():
            feats = calculate_features(row['grna_seq'], row['target_seq'])
            X.append(feats)
        
        X = pd.DataFrame(X).fillna(0)
        print(f"Generated {X.shape[1]} features")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=42)
        print(f"Training set: {X_train.shape[0]} examples")
        print(f"Test set: {X_test.shape[0]} examples")
        
        # Train model
        model, importances = train_model(X_train, y_train, model_type=args.model_type, hyperparameter_tuning=args.tune)
        
        # Evaluate
        r2, rmse, eval_plot = evaluate_model(model, X_test, y_test)
        
        # Generate plots if requested
        if args.plot:
            # Feature importance plot
            plot_dir = 'model_plots'
            os.makedirs(plot_dir, exist_ok=True)
            
            importance_file = os.path.join(plot_dir, f'{args.model_type}_importance.png')
            save_feature_importance_plot(importances, importance_file)
            
            # Evaluation plot
            eval_file = os.path.join(plot_dir, f'{args.model_type}_evaluation.png')
            eval_plot.savefig(eval_file)
            print(f"Evaluation plot saved to {eval_file}")
        
        # Save model
        print(f"Saving model to {args.output}")
        with open(args.output, 'wb') as f:
            pickle.dump({
                'model': model,
                'features': X.columns.tolist(),
                'scaler': StandardScaler().fit(X),
                'model_type': args.model_type,
                'metrics': {
                    'r2': r2,
                    'rmse': rmse
                },
                'feature_importances': importances.to_dict()
            }, f)
        print(f"Model saved to {args.output}")
    
    elif args.mode == 'generate':
        # Process FASTA file to generate gRNAs
        process_fasta(args.fasta_file, args.output, args.model, grna_length=args.length, pam=args.pam)
    
    elif args.mode == 'gene':
        # Find gRNAs for a specific gene
        extract_gene_and_find_grnas(args.fasta_file, args.gene_id, args.output, grna_length=args.length, pam=args.pam)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()