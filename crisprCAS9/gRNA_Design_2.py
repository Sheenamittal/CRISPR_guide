#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced CRISPR-Cas9 gRNA Efficiency Predictor and Generator
- Incorporates ViennaRNA for RNA structure prediction
- Comprehensive feature engineering for gRNA efficiency
- Multiple ML models with comparison and validation
- Off-target analysis capability
- Expanded documentation and visualization
"""
import pandas as pd
import numpy as np
from Bio.Seq import Seq
from Bio import SeqIO
import re
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, KFold
import xgboost as xgb
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import argparse
import warnings
import RNA  # ViennaRNA package
import subprocess
import tempfile
import joblib
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, spearmanr
from datetime import datetime
import time
import logging
import json
from tabulate import tabulate

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('crispr_predictor.log')
    ]
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# --- ViennaRNA Integration ---
def calculate_rna_structure(sequence):
    """
    Calculate RNA secondary structure features using ViennaRNA
    
    Args:
        sequence: RNA sequence (will convert T to U if needed)
    
    Returns:
        Dictionary of structure features
    """
    # Convert DNA to RNA if needed
    rna_seq = sequence.replace('T', 'U')
    
    try:
        # Get minimum free energy and structure
        (structure, mfe) = RNA.fold(rna_seq)
        
        # Create fold compound for partition function calculations
        fc = RNA.fold_compound(rna_seq)
        
        # Calculate partition function
        fc.pf()
        
        # Get ensemble diversity
        ensemble_diversity = fc.mean_bp_distance()
        
        # Calculate base pairing probabilities
        bp_probabilities = fc.bpp()
        
        # Get positional entropy (measure of structural flexibility)
        positional_entropy = [0] * len(rna_seq)
        for i in range(len(rna_seq)):
            for j in range(i+1, len(rna_seq)):
                if (i+1, j+1) in bp_probabilities:
                    p = bp_probabilities[(i+1, j+1)]
                    if p > 0:
                        positional_entropy[i] -= p * np.log(p)
                        positional_entropy[j] -= p * np.log(p)
        
        # Calculate average positional entropy
        avg_entropy = sum(positional_entropy) / len(positional_entropy)
        
        # Count number of hairpins
        hairpin_count = structure.count('(') - structure.count('.')
        hairpin_count = max(0, hairpin_count)
        
        # Calculate structure accessibility (percentage of unpaired nucleotides)
        unpaired = structure.count('.')
        accessibility = unpaired / len(structure)
        
        # Analyze seed region (PAM proximal 8nt)
        seed_region = rna_seq[-8:]
        seed_structure = structure[-8:]
        seed_unpaired = seed_structure.count('.')
        seed_accessibility = seed_unpaired / len(seed_structure) if len(seed_structure) > 0 else 0
        
        # Calculate the five and three prime structures
        five_prime_structure = structure[:5]
        three_prime_structure = structure[-5:]
        five_prime_unpaired = five_prime_structure.count('.')
        three_prime_unpaired = three_prime_structure.count('.')
        
        # Return all features
        return {
            'mfe': mfe,
            'ensemble_diversity': ensemble_diversity,
            'avg_positional_entropy': avg_entropy,
            'structure_accessibility': accessibility,
            'hairpin_count': hairpin_count,
            'seed_accessibility': seed_accessibility,
            'five_prime_unpaired': five_prime_unpaired,
            'three_prime_unpaired': three_prime_unpaired,
            'structure': structure
        }
    except Exception as e:
        logger.warning(f"Error in RNA structure calculation: {e}")
        # Return default values if ViennaRNA calculation fails
        return {
            'mfe': 0,
            'ensemble_diversity': 0,
            'avg_positional_entropy': 0,
            'structure_accessibility': 0,
            'hairpin_count': 0,
            'seed_accessibility': 0,
            'five_prime_unpaired': 0,
            'three_prime_unpaired': 0,
            'structure': '.' * len(rna_seq)
        }

# --- Helper Functions ---
def calculate_deltaG(grna_seq, target_seq):
    """
    Calculate binding energy (delta G) between gRNA and target DNA sequence
    Using ViennaRNA's energy parameters for more accurate prediction
    """
    # Convert DNA to RNA
    grna_rna = grna_seq.replace('T', 'U')
    
    # Create RNA-DNA hybrid by replacing T with U in target
    target_rna = target_seq.replace('T', 'U')
    
    # Reverse complement of target is what binds to gRNA
    target_rc = str(Seq(target_rna).reverse_complement())
    target_rc = target_rc.replace('T', 'U')
    
    try:
        # Use ViennaRNA to calculate cofold energy
        hybrid_seq = grna_rna + "&" + target_rc
        (structure, mfe) = RNA.cofold(hybrid_seq)
        return mfe
    except Exception as e:
        logger.warning(f"Error calculating deltaG: {e}")
        # Fallback to basic computation if ViennaRNA fails
        pair_energies = {
            'AU': -0.9, 'UA': -0.9,
            'GC': -2.1, 'CG': -2.1,
            'GU': -0.5, 'UG': -0.5
        }
        
        energy = 0
        for i in range(min(len(grna_rna), len(target_rc))):
            pair = grna_rna[i] + target_rc[i]
            if pair in pair_energies:
                energy += pair_energies[pair]
        
        return energy

def calculate_self_complementarity(seq):
    """Calculate self-complementarity score using ViennaRNA"""
    # Convert to RNA
    rna_seq = seq.replace('T', 'U')
    
    try:
        # Get minimum free energy of folding
        (structure, mfe) = RNA.fold(rna_seq)
        # Return negative MFE (more negative = more self-complementarity)
        return mfe
    except Exception as e:
        logger.warning(f"Error in self-complementarity calculation: {e}")
        # Fallback method
        rev_comp = str(Seq(seq).reverse_complement())
        score = 0
        
        for i in range(len(seq) - 2):
            for j in range(3, min(8, len(seq) - i)):
                if seq[i:i+j] in rev_comp:
                    score += j * j
        
        return -score/100  # Convert to negative value similar to MFE scale

def calculate_gc_content(seq):
    """Calculate GC content of a sequence"""
    return (seq.count('G') + seq.count('C')) / len(seq) if len(seq) > 0 else 0

def calculate_repeat_score(seq):
    """Calculate score for repeat sequences (dinucleotide, trinucleotide)"""
    dinuc_repeats = ['AA', 'TT', 'CC', 'GG']
    trinuc_repeats = ['AAA', 'TTT', 'CCC', 'GGG']
    
    # Count dinucleotide repeats
    dinuc_count = sum(seq.count(dinuc*2) for dinuc in dinuc_repeats)
    
    # Count trinucleotide repeats
    trinuc_count = sum(seq.count(trinuc) for trinuc in trinuc_repeats)
    
    # Weight and combine
    return dinuc_count + trinuc_count * 2

def check_common_pam_presence(seq, pam_list=None):
    """Check if the sequence contains common PAM sites"""
    if pam_list is None:
        pam_list = ['GG', 'AG', 'GA']  # NGG, NAG, NGA
    
    # Count occurrences of PAMs
    count = 0
    for pam in pam_list:
        count += seq.count(pam)
    
    return count

# --- Comprehensive Feature Engineering ---
def calculate_features(grna_seq, target_seq, target_genome=None, include_structure=True):
    """
    Calculate comprehensive features for gRNA efficiency prediction
    
    Args:
        grna_seq: gRNA sequence
        target_seq: Target DNA sequence
        target_genome: Surrounding genomic context (optional)
        include_structure: Whether to include RNA structure features
        
    Returns:
        Dictionary of features
    """
    features = {}
    
    # Normalize sequence lengths and cases
    grna_seq = grna_seq.upper()
    target_seq = target_seq.upper()
    
    # Basic sequence features
    features['length'] = len(grna_seq)
    
    # 1. GC content features
    gc = calculate_gc_content(grna_seq)
    features['GC_content'] = gc
    
    # GC content in different regions
    window_size = min(4, len(grna_seq) // 3)
    for i in range(0, len(grna_seq), window_size):
        window = grna_seq[i:i+window_size]
        if window:  # Ensure window isn't empty
            features[f'GC_window_{i+1}_{min(i+window_size, len(grna_seq))}'] = calculate_gc_content(window)
    
    # Seed region (8bp at 3' end of gRNA) GC content
    seed_region = grna_seq[-8:] if len(grna_seq) >= 8 else grna_seq
    features['seed_GC'] = calculate_gc_content(seed_region)
    
    # 2. Position-specific nucleotide features
    for i in range(min(len(grna_seq), 20)):  # Up to 20 positions
        for nuc in "ACGT":
            features[f'pos_{i+1}_{nuc}'] = 1 if i < len(grna_seq) and grna_seq[i] == nuc else 0
    
    # 3. Dinucleotide composition
    for first in "ACGT":
        for second in "ACGT":
            dimer = first + second
            features[f'dimer_{dimer}'] = grna_seq.count(dimer) / max(1, len(grna_seq) - 1)
    
    # 4. Thermodynamic features
    features['deltaG'] = calculate_deltaG(grna_seq, target_seq)
    features['self_complementarity'] = calculate_self_complementarity(grna_seq)
    
    # 5. Sequence motifs
    features['repeat_score'] = calculate_repeat_score(grna_seq)
    
    # Common motifs
    motifs = ['GCC', 'CGG', 'AAA', 'TTT', 'GGG', 'CCC', 'GGGG', 'CCCC', 'AAAA', 'TTTT']
    for motif in motifs:
        features[f'{motif}_count'] = grna_seq.count(motif)
    
    # 6. RNA secondary structure features (using ViennaRNA)
    if include_structure:
        rna_structure = calculate_rna_structure(grna_seq)
        for key, value in rna_structure.items():
            if key != 'structure':  # Don't include the dot-bracket notation in features
                features[f'rna_{key}'] = value
    
    # 7. PAM-proximal region features
    if len(grna_seq) >= 3:
        features['PAM_minus_1'] = 1 if grna_seq[-1] == 'G' else 0
        features['PAM_minus_2'] = 1 if grna_seq[-2] == 'G' else 0
        features['PAM_minus_3'] = 1 if grna_seq[-3] == 'G' else 0
    
    # 8. Homopolymer runs
    for nuc in "ACGT":
        # Find the longest run of each nucleotide
        longest_run = 0
        current_run = 0
        for base in grna_seq:
            if base == nuc:
                current_run += 1
                longest_run = max(longest_run, current_run)
            else:
                current_run = 0
        features[f'max_{nuc}_run'] = longest_run
    
    # 9. Alternative PAM sites within gRNA
    features['internal_pam_count'] = check_common_pam_presence(grna_seq)
    
    # 10. Melting temperature estimation (simplified)
    # Wallace rule: Tm = 2°C × (A+T) + 4°C × (G+C)
    features['melting_temp'] = 2 * (grna_seq.count('A') + grna_seq.count('T')) + 4 * (grna_seq.count('G') + grna_seq.count('C'))
    
    # 11. First and last nucleotide preferences
    for nuc in "ACGT":
        features[f'first_{nuc}'] = 1 if grna_seq[0] == nuc else 0
        features[f'last_{nuc}'] = 1 if grna_seq[-1] == nuc else 0
    
    return features

# --- Off-target Analysis ---
def calculate_off_target_score(grna_seq, genome_seq, pam='NGG', max_mismatches=4):
    """
    Calculate potential off-target sites
    
    Args:
        grna_seq: gRNA sequence
        genome_seq: Genome sequence to search
        pam: PAM sequence (default: NGG)
        max_mismatches: Maximum allowed mismatches
        
    Returns:
        Off-target score and list of potential off-target sites
    """
    # Convert PAM to regex
    pam_regex = pam.replace('N', '[ACGT]')
    
    # Create regex pattern with mismatches
    pattern = ''
    for base in grna_seq:
        # For each position, allow any base
        pattern += f'[ACGT]'
    
    pattern += pam_regex
    
    # Find all matches in genome
    potential_sites = []
    
    for match in re.finditer(pattern, genome_seq):
        match_seq = match.group(0)[:-len(pam.replace('N', 'A'))]  # Exclude PAM
        mismatches = sum(1 for a, b in zip(grna_seq, match_seq) if a != b)
        
        if mismatches <= max_mismatches:
            # Calculate weight based on number and position of mismatches
            # Mismatches in seed region (PAM proximal) are penalized more
            seed_mismatches = sum(1 for i, (a, b) in enumerate(zip(grna_seq[-8:], match_seq[-8:])) if a != b)
            non_seed_mismatches = mismatches - seed_mismatches
            
            # MIT scoring: mismatches in seed region count more
            weight = (1 / (2 ** seed_mismatches)) * (1 / (4 ** non_seed_mismatches))
            
            potential_sites.append({
                'site': match_seq,
                'position': match.start(),
                'mismatches': mismatches,
                'seed_mismatches': seed_mismatches,
                'weight': weight
            })
    
    # Calculate overall off-target score (sum of weights)
    off_target_score = sum(site['weight'] for site in potential_sites)
    
    return {
        'off_target_score': off_target_score,
        'potential_sites': potential_sites,
        'number_of_sites': len(potential_sites)
    }

# --- gRNA Generation ---
def find_grnas(sequence, pam_pattern='NGG', grna_length=20):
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

# --- Rule-based Prediction ---
def predict_grna_efficiency_rule_based(grna_seq, context_seq=None):
    """
    Predict gRNA efficiency using a comprehensive rule-based approach
    combining insights from multiple scoring systems
    
    Args:
        grna_seq: gRNA sequence
        context_seq: Context sequence (optional)
        
    Returns:
        Efficiency score between 0 and 1
    """
    # Ensure uppercase
    grna_seq = grna_seq.upper()
    
    # Base score
    score = 0.6
    
    # --- Sequence composition rules ---
    
    # GC content (optimal: 40-60%)
    gc_content = calculate_gc_content(grna_seq)
    if 0.4 <= gc_content <= 0.6:
        score += 0.1
    elif gc_content < 0.3 or gc_content > 0.7:
        score -= 0.2
    
    # --- Position-specific rules ---
    
    # Doench Rule Set 2 inspired rules
    if len(grna_seq) >= 20:
        # PAM proximal preferences (positions 16-20 in 1-based indexing)
        if grna_seq[-1] == 'G':  # Position 20
            score += 0.05
        if grna_seq[-2] == 'G':  # Position 19
            score += 0.05
        if grna_seq[-3] == 'G':  # Position 18
            score += 0.03
            
        # Middle positions
        if grna_seq[9] == 'G':  # Position 10
            score += 0.01
        if grna_seq[12] == 'A':  # Position 13
            score += 0.01
            
        # 5' end preferences
        if grna_seq[0] == 'G':  # Position 1
            score += 0.05  # Needed for U6 promoter
        elif grna_seq[0] == 'C':  # Position 1
            score += 0.02
    
    # --- Avoid motifs ---
    
    # Avoid poly-T (4+ Ts can terminate RNA Pol III transcription)
    if 'TTTT' in grna_seq:
        score -= 0.25
    
    # Avoid poly-G or poly-C stretches (form secondary structures)
    if 'GGGG' in grna_seq:
        score -= 0.2
    if 'CCCC' in grna_seq:
        score -= 0.15
    
    # --- Seed region importance (8bp proximal to PAM) ---
    if len(grna_seq) >= 8:
        seed_region = grna_seq[-8:]
        seed_gc = calculate_gc_content(seed_region)
        
        # Optimal seed GC between 35-65%
        if 0.35 <= seed_gc <= 0.65:
            score += 0.1
        elif seed_gc < 0.25 or seed_gc > 0.75:
            score -= 0.1
    
    # --- RNA structure penalties ---
    rna_structure = calculate_rna_structure(grna_seq)
    
    # Strong secondary structures decrease efficiency
    if rna_structure['mfe'] < -12:  # Very stable structure
        score -= 0.15
    elif rna_structure['mfe'] < -8:  # Moderately stable structure
        score -= 0.07
    
    # Seed region accessibility is critical
    if rna_structure['seed_accessibility'] < 0.5:
        score -= 0.15
    
    # --- Ensure score is between 0 and 1 ---
    score = max(0, min(1, score))
    
    return score

# --- Model Training ---
def train_model(X, y, model_type='xgboost', hyperparameter_tuning=False):
    """
    Train efficiency prediction model with multiple options
    
    Args:
        X: Feature DataFrame
        y: Target values
        model_type: Type of model
        hyperparameter_tuning: Whether to perform grid search
    
    Returns:
        Tuple of (trained model, feature importances)
    """
    logger.info(f"Training {model_type} model...")
    
    # Define model parameters and grid search parameters based on model type
    if model_type == 'xgboost':
        model_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'reg:squarederror',
            'random_state': 42
        }
        
        grid_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        
        model = xgb.XGBRegressor(**model_params)
        
    elif model_type == 'random_forest':
        model_params = {
            'n_estimators': 200,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42
        }
        
        grid_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        model = RandomForestRegressor(**model_params)
        
    elif model_type == 'gradient_boosting':
        model_params = {
            'n_estimators': 200,
            'max_depth': 3,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'random_state': 42
        }
        
        grid_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [2, 3, 4],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.7, 0.8, 0.9]
        }
        
        model = GradientBoostingRegressor(**model_params)
        
    elif model_type == 'svm':
        model_params = {
            'kernel': 'rbf',
            'C': 1.0,
            'epsilon': 0.1,
            'gamma': 'scale',
            'random_state': 42
        }
        
        grid_params = {
            'kernel': ['linear', 'rbf'],
            'C': [0.1, 1, 10],
            'epsilon': [0.01, 0.1, 0.2],
            'gamma': ['scale', 'auto']
        }
        
        model = SVR(**model_params)
        
    elif model_type == 'elastic_net':
        model_params = {
            'alpha': 0.1,
            'l1_ratio': 0.5,
            'max_iter': 2000,
            'random_state': 42
        }
        
        grid_params = {
            'alpha': [0.01, 0.1, 1.0],
            'l1_ratio': [0.1, 0.5, 0.9],
            'max_iter': [1000, 2000]
        }
        
        model = ElasticNet(**model_params)
        
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Hyperparameter tuning if requested
    if hyperparameter_tuning:
        logger.info("Performing hyperparameter tuning...")
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=grid_params,
            cv=5,
            scoring='neg_mean_squared_error',
            verbose=1,
            n_jobs=-1
        )
        
        grid_search.fit(X, y)
        
        # Best model
        model = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
    else:
        # Train with default parameters
        model.fit(X, y)
    
    # Get feature importances if available
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    return model, importances

# --- Model Evaluation ---
def evaluate_model(model, X_test, y_test, model_name=None):
    """
    Comprehensive model evaluation
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target values
        model_name: Name of the model (optional)
    
    Returns:
        Dictionary of evaluation metrics and plots
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    pearson_corr, _ = pearsonr(y_test, y_pred)
    spearman_corr, _ = spearmanr(y_test, y_pred)
    
    # Log results
    logger.info(f"Model Evaluation Metrics:")
    logger.info(f"  R² Score: {r2:.3f}")
    logger.info(f"  RMSE: {rmse:.3f}")
    logger.info(f"  MAE: {mae:.3f}")
    logger.info(f"  Pearson correlation: {pearson_corr:.3f}")
    logger.info(f"  Spearman correlation: {spearman_corr:.3f}")
    
    # Create evaluation plot
    fig = plt.figure(figsize=(12, 10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1])
    
    # Scatter plot
    ax1 = plt.subplot(gs[0, :])
    scatter = ax1.scatter(y_test, y_pred, alpha=0.6, c='#3498db')
    
    # Add perfect prediction line
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    # Label the plot
    model_title = f"{model_name} Model" if model_name else "Model"
    ax1.set_title(f'Actual vs Predicted gRNA Efficiency - {model_title}', fontsize=14)
    ax1.set_xlabel('Actual Efficiency', fontsize=12)
    ax1.set_ylabel('Predicted Efficiency', fontsize=12)
    
    # Add metrics text
    metrics_text = f"R²: {r2:.3f}\nRMSE: {rmse:.3f}\nMAE: {mae:.3f}\n"
    metrics_text += f"Pearson r: {pearson_corr:.3f}\nSpearman ρ: {spearman_corr:.3f}"
    ax1.text(0.05, 0.95, metrics_text, transform=ax1.transAxes, 
             fontsize=11, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Residual plot
    ax2 = plt.subplot(gs[1, :])
    residuals = y_test - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, c='#e74c3c')
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_title('Residual Plot', fontsize=14)
    ax2.set_xlabel('Predicted Values', fontsize=12)
    ax2.set_ylabel('Residuals', fontsize=12)
    
    plt.tight_layout()
    
    # Prepare return dictionary
    evaluation = {
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'pearson_correlation': pearson_corr,
        'spearman_correlation': spearman_corr,
        'plot': fig,
        'predictions': y_pred,
        'actual': y_test
    }
    
    return evaluation

# --- Data Loading and Processing ---
def load_data(file_path, format_type='csv'):
    """
    Load training data for gRNA efficiency
    
    Args:
        file_path: Path to data file
        format_type: File format (csv, excel, or fasta)
    
    Returns:
        DataFrame containing gRNA sequences and efficiency scores
    """
    logger.info(f"Loading data from {file_path}")
    
    if format_type == 'csv':
        df = pd.read_csv(file_path)
    elif format_type == 'excel':
        df = pd.read_excel(file_path)
    elif format_type == 'fasta':
        records = []
        for record in SeqIO.parse(file_path, "fasta"):
            # Extract sequence and efficiency from description if available
            seq = str(record.seq)
            desc = record.description
            
            # Try to extract efficiency from description
            efficiency = None
            match = re.search(r'efficiency[=:](\d+\.\d+)', desc, re.IGNORECASE)
            if match:
                efficiency = float(match.group(1))
            
            records.append({
                'grna_seq': seq,
                'efficiency': efficiency,
                'description': desc
            })
        df = pd.DataFrame(records)
    else:
        raise ValueError(f"Unsupported format: {format_type}")
    
    # Check required columns
    required_cols = ['grna_seq']
    for col in required_cols:
        if col not in df.columns:
            # Try alternative naming
            alt_names = {
                'grna_seq': ['sequence', 'guide_sequence', 'sgRNA', 'gRNA'],
                'efficiency': ['activity', 'score', 'efficacy']
            }
            
            matched = False
            for alt in alt_names.get(col, []):
                if alt in df.columns:
                    df[col] = df[alt]
                    matched = True
                    break
            
            if not matched:
                raise ValueError(f"Required column {col} not found in data")
    
    # Log summary of loaded data
    logger.info(f"Loaded {len(df)} records")
    return df

def prepare_features(df, include_structure=True, target_col='efficiency'):
    """
    Prepare feature matrix and target vector from DataFrame
    
    Args:
        df: DataFrame containing gRNA sequences
        include_structure: Whether to include RNA structure features
        target_col: Column name for efficiency scores
    
    Returns:
        Tuple of (X, y) - features and target values
    """
    # Check if target column exists
    has_target = target_col in df.columns and not df[target_col].isna().all()
    
    # Initialize empty lists for features and targets
    feature_list = []
    target_list = []
    
    # Process each gRNA
    for idx, row in df.iterrows():
        grna_seq = row['grna_seq']
        
        # Skip invalid sequences
        if pd.isna(grna_seq) or not all(base in 'ACGTacgt' for base in grna_seq):
            continue
        
        # Get target sequence if available
        target_seq = row.get('target_seq', grna_seq)
        
        # Calculate features
        features = calculate_features(grna_seq, target_seq, include_structure=include_structure)
        feature_list.append(features)
        
        # Add target value if available
        if has_target:
            target_list.append(row[target_col])
    
    # Convert to DataFrame
    X = pd.DataFrame(feature_list)
    
    # Handle missing values
    X = X.fillna(X.mean())
    
    # Return appropriate tuple
    if has_target:
        y = np.array(target_list)
        return X, y
    else:
        return X, None

# --- Visualization Functions ---
def plot_feature_importance(importances, top_n=20, title=None):
    """
    Plot feature importance
    
    Args:
        importances: DataFrame with 'feature' and 'importance' columns
        top_n: Number of top features to show
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    # Get top N features
    top_features = importances.head(top_n)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=top_features, ax=ax)
    
    # Set title and labels
    if title:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title(f'Top {top_n} Feature Importances', fontsize=14)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    
    plt.tight_layout()
    return fig

def plot_grna_efficiency_scores(grnas, score_column):
    """
    Plot gRNA efficiency scores
    
    Args:
        grnas: DataFrame of gRNAs with efficiency scores
        score_column: Column name for scores to plot
    
    Returns:
        Matplotlib figure
    """
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Sort gRNAs by score
    sorted_grnas = grnas.sort_values(score_column, ascending=False)
    
    # Create bar plot
    bar_plot = ax.bar(
        range(len(sorted_grnas)),
        sorted_grnas[score_column],
        color=plt.cm.viridis(sorted_grnas[score_column]/sorted_grnas[score_column].max())
    )
    
    # Set labels and title
    ax.set_xlabel('gRNA Index', fontsize=12)
    ax.set_ylabel('Efficiency Score', fontsize=12)
    ax.set_title('gRNA Efficiency Scores', fontsize=14)
    
    # Add horizontal line for median
    median_score = sorted_grnas[score_column].median()
    ax.axhline(y=median_score, color='r', linestyle='--', label=f'Median: {median_score:.3f}')
    
    # Add legend
    ax.legend()
    
    plt.tight_layout()
    return fig

def visualize_rna_structure(sequence, structure=None):
    """
    Create a visual representation of RNA structure
    
    Args:
        sequence: RNA sequence
        structure: Dot-bracket notation (calculated if not provided)
    
    Returns:
        Matplotlib figure
    """
    # Convert DNA to RNA if needed
    rna_seq = sequence.replace('T', 'U')
    
    # Calculate structure if not provided
    if structure is None:
        structure = calculate_rna_structure(sequence)['structure']
    
    # Create figure
    fig = plt.figure(figsize=(12, 5))
    
    # Create a simplified 2D representation
    ax = fig.add_subplot(111)
    
    # Draw nucleotides as circles
    radius = 0.4
    colors = {'A': '#FF9999', 'U': '#99FF99', 'G': '#9999FF', 'C': '#FFFF99'}
    
    for i, (nt, struct) in enumerate(zip(rna_seq, structure)):
        x = i
        # Put unpaired nucleotides above, paired below
        y = 1 if struct == '.' else -1
        
        # Draw circle
        circle = plt.Circle((x, y), radius, color=colors.get(nt, '#CCCCCC'), alpha=0.7)
        ax.add_patch(circle)
        
        # Add nucleotide letter
        ax.text(x, y, nt, ha='center', va='center', fontweight='bold')
    
    # Find paired positions and draw connecting lines
    stack = []
    for i, char in enumerate(structure):
        if char == '(':
            stack.append(i)
        elif char == ')':
            if stack:
                start = stack.pop()
                # Draw connecting line
                ax.plot([start, i], [-1-radius, -1-radius], 'k-', alpha=0.5)
    
    # Set plot limits and labels
    ax.set_xlim(-1, len(rna_seq))
    ax.set_ylim(-3, 3)
    ax.set_title('RNA Secondary Structure Visualization', fontsize=14)
    ax.set_xlabel('Nucleotide Position', fontsize=12)
    ax.axis('equal')
    ax.axis('off')
    
    plt.tight_layout()
    return fig

# --- Model Persistence ---
def save_model(model, name, features=None, output_dir='models'):
    """
    Save trained model and metadata
    
    Args:
        model: Trained model
        name: Model name
        features: Feature importance DataFrame
        output_dir: Directory to save model
    """
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = os.path.join(output_dir, f"{name}_{timestamp}.joblib")
    
    # Save model with joblib
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save feature importance if available
    if features is not None:
        features_path = os.path.join(output_dir, f"{name}_{timestamp}_features.csv")
        features.to_csv(features_path, index=False)
        logger.info(f"Feature importances saved to {features_path}")
    
    # Create metadata
    metadata = {
        'model_name': name,
        'timestamp': timestamp,
        'features': list(features['feature']) if features is not None else None,
        'model_type': type(model).__name__,
        'model_path': model_path
    }
    
    # Save metadata
    metadata_path = os.path.join(output_dir, f"{name}_{timestamp}_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Metadata saved to {metadata_path}")

def load_model(model_path):
    """
    Load trained model
    
    Args:
        model_path: Path to saved model
    
    Returns:
        Loaded model
    """
    logger.info(f"Loading model from {model_path}")
    
    # Load with joblib
    model = joblib.load(model_path)
    
    # Check if metadata exists
    metadata_path = model_path.replace('.joblib', '_metadata.json')
    metadata = None
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        logger.info(f"Loaded model: {metadata.get('model_name', 'Unknown')}")
    
    return model, metadata

# --- Batch Processing ---
def process_fasta(fasta_file, model=None, output_file=None, pam='NGG', grna_length=20):
    """
    Process a FASTA file to find and evaluate gRNAs
    
    Args:
        fasta_file: Input FASTA file
        model: Trained model (optional)
        output_file: Output file path (optional)
        pam: PAM sequence
        grna_length: gRNA length
    
    Returns:
        DataFrame of gRNAs with scores
    """
    logger.info(f"Processing FASTA file: {fasta_file}")
    
    # Read FASTA file
    all_grnas = []
    
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq = str(record.seq).upper()
        
        # Find gRNAs
        grnas = find_grnas(seq, pam_pattern=pam, grna_length=grna_length)
        
        # Add source
        for grna in grnas:
            grna['source'] = record.id
        
        # Add to list
        all_grnas.extend(grnas)
    
    # Create DataFrame
    df = pd.DataFrame(all_grnas)
    
    # Calculate features and scores
    if not df.empty:
        # Calculate features
        X = pd.DataFrame([calculate_features(row['grna_seq'], row['target_seq']) for _, row in df.iterrows()])
        
        # Rule-based scores
        df['rule_score'] = df['grna_seq'].apply(predict_grna_efficiency_rule_based)
        
        # Model-based scores if model is provided
        if model is not None:
            df['model_score'] = model.predict(X)
            
            # Combined score (average of rule and model)
            df['combined_score'] = (df['rule_score'] + df['model_score']) / 2
        
        # Sort by score
        if 'combined_score' in df.columns:
            df = df.sort_values('combined_score', ascending=False)
        else:
            df = df.sort_values('rule_score', ascending=False)
    
    # Save to file if specified
    if output_file and not df.empty:
        if output_file.endswith('.csv'):
            df.to_csv(output_file, index=False)
        elif output_file.endswith('.xlsx'):
            df.to_excel(output_file, index=False)
        else:
            df.to_csv(output_file + '.csv', index=False)
        
        logger.info(f"Results saved to {output_file}")
    
    return df

# --- Main Application Function ---
def main():
    """Main application entry point"""
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Enhanced CRISPR-Cas9 gRNA Efficiency Predictor')
    
    # Input options
    parser.add_argument('--input', type=str, help='Input file path (CSV, Excel, or FASTA)')
    parser.add_argument('--format', type=str, default='csv', choices=['csv', 'excel', 'fasta'], 
                        help='Input file format')
    parser.add_argument('--sequence', type=str, help='Direct sequence input')
    
    # Model options
    parser.add_argument('--train', action='store_true', help='Train new model')
    parser.add_argument('--model_type', type=str, default='xgboost',
                        choices=['xgboost', 'random_forest', 'gradient_boosting', 'svm', 'elastic_net'],
                        help='Model type for training')
    parser.add_argument('--load_model', type=str, help='Load saved model')
    parser.add_argument('--save_model', type=str, help='Save model with specified name')
    parser.add_argument('--tune', action='store_true', help='Perform hyperparameter tuning')
    
    # gRNA finding options
    parser.add_argument('--find_grnas', action='store_true', help='Find gRNAs in sequence')
    parser.add_argument('--pam', type=str, default='NGG', help='PAM sequence')
    parser.add_argument('--grna_length', type=int, default=20, help='gRNA length')
    
    # Output options
    parser.add_argument('--output', type=str, help='Output file path')
    parser.add_argument('--top_n', type=int, default=10, help='Number of top gRNAs to output')
    parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set up output directory
    output_dir = os.path.dirname(args.output) if args.output else '.'
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize model
    model = None
    
    # --- Handle training data ---
    if args.train and args.input:
        # Load training data
        df = load_data(args.input, args.format)
        
        # Prepare features
        X, y = prepare_features(df)
        
        if X is not None and y is not None:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train model
            model, importances = train_model(X_train, y_train, model_type=args.model_type, 
                                            hyperparameter_tuning=args.tune)
            
            # Evaluate model
            evaluation = evaluate_model(model, X_test, y_test, model_name=args.model_type)
            
            # Save model if requested
            if args.save_model:
                save_model(model, args.save_model, importances)
            
            # Display evaluation results
            print("\n" + "="*50)
            print(f"Model Evaluation Results ({args.model_type}):")
            print("="*50)
            print(f"R² Score: {evaluation['r2']:.3f}")
            print(f"RMSE: {evaluation['rmse']:.3f}")
            print(f"MAE: {evaluation['mae']:.3f}")
            print(f"Pearson correlation: {evaluation['pearson_correlation']:.3f}")
            print(f"Spearman correlation: {evaluation['spearman_correlation']:.3f}")
            print("="*50 + "\n")
            
            # Create visualizations if requested
            if args.visualize:
                # Feature importance
                if importances is not None:
                    fig = plot_feature_importance(importances)
                    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
                
                # Evaluation plot
                plt.figure(evaluation['plot'].number)
                plt.savefig(os.path.join(output_dir, 'model_evaluation.png'), dpi=300)
    
    # --- Load saved model ---
    elif args.load_model:
        model, _ = load_model(args.load_model)
    
    # --- Find and evaluate gRNAs ---
    if args.find_grnas:
        # Process sequence input
        if args.sequence:
            # Direct sequence input
            seq = args.sequence.upper()
            
            # Find gRNAs
            grnas = find_grnas(seq, pam_pattern=args.pam, grna_length=args.grna_length)
            
            # Create DataFrame
            grna_df = pd.DataFrame(grnas)
            
        elif args.input and args.format == 'fasta':
            # Process FASTA file
            grna_df = process_fasta(args.input, model, args.output, args.pam, args.grna_length)
        else:
            logger.error("Need sequence input (--sequence) or FASTA file (--input) for finding gRNAs")
            return
        
        # Calculate scores if not already done
        if not grna_df.empty and 'rule_score' not in grna_df.columns:
            # Rule-based scores
            grna_df['rule_score'] = grna_df['grna_seq'].apply(predict_grna_efficiency_rule_based)
            
            # Model-based scores if model is provided
            if model is not None:
                # Calculate features
                X = pd.DataFrame([calculate_features(row['grna_seq'], row['target_seq']) 
                                 for _, row in grna_df.iterrows()])
                
                # Predict scores
                grna_df['model_score'] = model.predict(X)
                
                # Combined score
                grna_df['combined_score'] = (grna_df['rule_score'] + grna_df['model_score']) / 2
                
                # Sort by combined score
                grna_df = grna_df.sort_values('combined_score', ascending=False)
            else:
                # Sort by rule score
                grna_df = grna_df.sort_values('rule_score', ascending=False)
            
            # Get top N results
            top_grnas = grna_df.head(args.top_n)
            
            # Display results
            print("\n" + "="*80)
            print(f"Top {args.top_n} gRNAs:")
            print("="*80)
            
            # Format for display
            display_cols = ['grna_seq', 'pam', 'strand', 'start', 'end']
            if 'combined_score' in grna_df.columns:
                display_cols.extend(['rule_score', 'model_score', 'combined_score'])
            else:
                display_cols.append('rule_score')
            
            print(tabulate(top_grnas[display_cols], headers='keys', tablefmt='psql'))
            print("="*80 + "\n")
            
            # Save results if output file is specified
            if args.output:
                if args.output.endswith('.csv'):
                    grna_df.to_csv(args.output, index=False)
                elif args.output.endswith('.xlsx'):
                    grna_df.to_excel(args.output, index=False)
                else:
                    grna_df.to_csv(args.output + '.csv', index=False)
                
                logger.info(f"Results saved to {args.output}")
            
            # Create visualizations if requested
            if args.visualize:
                # Efficiency scores
                if 'combined_score' in grna_df.columns:
                    score_col = 'combined_score'
                else:
                    score_col = 'rule_score'
                
                fig = plot_grna_efficiency_scores(grna_df, score_col)
                plt.savefig(os.path.join(output_dir, 'grna_scores.png'), dpi=300)
                
                # RNA structure for top gRNA
                if not top_grnas.empty:
                    top_grna = top_grnas.iloc[0]['grna_seq']
                    fig = visualize_rna_structure(top_grna)
                    plt.savefig(os.path.join(output_dir, 'top_grna_structure.png'), dpi=300)

if __name__ == "__main__":
    # Start time
    start_time = time.time()
    
    # Run application
    main()
    
    # End time
    end_time = time.time()
    
    # Log execution time
    logger.info(f"Execution completed in {end_time - start_time:.2f} seconds")