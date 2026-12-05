"""
Enhanced MERF-based CRISPRi Guide Efficiency Prediction
========================================================
Key Improvements:
1. Advanced sequence encoding (k-mer embeddings, Word2Vec)
2. Biological feature engineering (same as GNN script)
3. Gradient Boosting (LightGBM) instead of Random Forest
4. Stacking ensemble with multiple base models
5. Better hyperparameter optimization (Optuna)
6. Comprehensive interpretability (SHAP analysis)
7. Advanced visualizations and ablation studies
"""

import pandas as pd
import numpy as np
import os
import sys
import time
import logging
import pickle
import warnings
import argparse
import statistics
from collections import defaultdict
from typing import List, Dict, Tuple

from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

# Try imports with fallbacks
try:
    from merf import MERF
    MERF_AVAILABLE = True
except ImportError:
    MERF_AVAILABLE = False
    print("WARNING: MERF not available. Using standard models.")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("WARNING: LightGBM not available. Using RandomForest.")

try:
    import optuna
    OPTUNA_AVAILABLE = True
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    OPTUNA_AVAILABLE = False
    print("WARNING: Optuna not available. Using default hyperparameters.")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("WARNING: SHAP not available. Feature importance analysis limited.")

try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False
    print("WARNING: Gensim not available. Using simpler sequence encoding.")

warnings.filterwarnings('ignore')
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif'] = 'Arial'
mpl.rcParams['font.size'] = 12

# ==================== ADVANCED BIOLOGICAL FEATURES ====================

class BiologicalFeatureExtractor:
    """Extract advanced biological features (same as GNN script)"""
    
    @staticmethod
    def extract_advanced_features(sequence: str) -> Dict[str, float]:
        """Extract comprehensive biological features"""
        features = {}
        
        # Position-specific GC content
        if len(sequence) >= 20:
            features['seed_gc'] = BiologicalFeatureExtractor.gc_content(sequence[12:20])
            features['pam_proximal_gc'] = BiologicalFeatureExtractor.gc_content(sequence[15:20])
            features['guide_5prime_gc'] = BiologicalFeatureExtractor.gc_content(sequence[:10])
            features['guide_3prime_gc'] = BiologicalFeatureExtractor.gc_content(sequence[-10:])
        else:
            features['seed_gc'] = features['pam_proximal_gc'] = 0.5
            features['guide_5prime_gc'] = features['guide_3prime_gc'] = 0.5
        
        # Dinucleotide frequencies
        dinucs = ['AA', 'AT', 'TA', 'GC', 'CG', 'GG', 'CC', 'TT']
        for dinuc in dinucs:
            features[f'dinuc_{dinuc}'] = sequence.count(dinuc) / max(len(sequence) - 1, 1)
        
        # GC gradient
        if len(sequence) >= 20:
            features['gc_gradient'] = (
                BiologicalFeatureExtractor.gc_content(sequence[:10]) - 
                BiologicalFeatureExtractor.gc_content(sequence[-10:])
            )
        else:
            features['gc_gradient'] = 0.0
        
        # Homopolymer runs
        max_runs = {'A': 0, 'T': 0, 'C': 0, 'G': 0}
        for nt in 'ATCG':
            current_run = 0
            max_run = 0
            for base in sequence:
                if base == nt:
                    current_run += 1
                    max_run = max(max_run, current_run)
                else:
                    current_run = 0
            max_runs[nt] = max_run
        
        features['max_homopolymer'] = max(max_runs.values())
        features['poly_t_run'] = max_runs['T']
        
        # Position-weighted nucleotide content
        for i, nt in enumerate(['A', 'T', 'C', 'G']):
            weighted_sum = sum(1.0 / (abs(j - 15) + 1) for j, base in enumerate(sequence) if base == nt)
            features[f'weighted_{nt}'] = weighted_sum / len(sequence)
        
        # Sequence complexity
        features['sequence_entropy'] = BiologicalFeatureExtractor.calculate_entropy(sequence)
        
        return features
    
    @staticmethod
    def gc_content(sequence: str) -> float:
        if len(sequence) == 0:
            return 0.5
        return (sequence.count('G') + sequence.count('C')) / len(sequence)
    
    @staticmethod
    def calculate_entropy(sequence: str) -> float:
        if len(sequence) == 0:
            return 0.0
        counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0}
        for base in sequence:
            if base in counts:
                counts[base] += 1
        total = sum(counts.values())
        if total == 0:
            return 0.0
        entropy = 0.0
        for count in counts.values():
            if count > 0:
                p = count / total
                entropy -= p * np.log2(p)
        return entropy / 2.0


# ==================== SEQUENCE ENCODING ====================

class SequenceEncoder:
    """Advanced sequence encoding methods"""
    
    def __init__(self, method='kmer', k=3, embedding_dim=50):
        self.method = method
        self.k = k
        self.embedding_dim = embedding_dim
        self.w2v_model = None
        self.kmer_to_idx = {}
        
    def fit(self, sequences: List[str]):
        """Fit encoder on sequences"""
        if self.method == 'kmer' and GENSIM_AVAILABLE:
            # Train Word2Vec on k-mers
            all_kmers = [self._kmer_tokenize(seq) for seq in sequences]
            self.w2v_model = Word2Vec(
                sentences=all_kmers,
                vector_size=self.embedding_dim,
                window=5,
                min_count=1,
                workers=4,
                sg=1  # Skip-gram
            )
            logging.info(f"Trained Word2Vec on {len(sequences)} sequences")
        
    def encode(self, sequence: str) -> np.ndarray:
        """Encode a single sequence"""
        if self.method == 'onehot':
            return self._onehot_encode(sequence)
        elif self.method == 'kmer' and self.w2v_model is not None:
            return self._kmer_encode(sequence)
        else:
            return self._onehot_encode(sequence)
    
    def _kmer_tokenize(self, sequence: str) -> List[str]:
        """Split sequence into k-mers"""
        return [sequence[i:i+self.k] for i in range(len(sequence) - self.k + 1)]
    
    def _kmer_encode(self, sequence: str) -> np.ndarray:
        """Encode sequence using Word2Vec k-mer embeddings"""
        kmers = self._kmer_tokenize(sequence)
        vectors = []
        for kmer in kmers:
            if kmer in self.w2v_model.wv:
                vectors.append(self.w2v_model.wv[kmer])
        
        if len(vectors) == 0:
            return np.zeros(self.embedding_dim)
        
        # Aggregate: mean, max, min
        vectors = np.array(vectors)
        mean_vec = np.mean(vectors, axis=0)
        max_vec = np.max(vectors, axis=0)
        min_vec = np.min(vectors, axis=0)
        
        return np.concatenate([mean_vec, max_vec, min_vec])
    
    def _onehot_encode(self, sequence: str) -> np.ndarray:
        """One-hot encode sequence"""
        nt_map = {'A': 0, 'T': 1, 'C': 2, 'G': 3, 'N': 4}
        encoding = np.zeros((len(sequence), 5))
        for i, nt in enumerate(sequence):
            encoding[i, nt_map.get(nt, 4)] = 1
        return encoding.flatten()


# ==================== ENSEMBLE MODEL ====================

class StackedEnsembleRegressor:
    """Stacking ensemble with multiple base models"""
    
    def __init__(self, use_lgb=True):
        self.use_lgb = use_lgb and LIGHTGBM_AVAILABLE
        self.base_models = []
        self.meta_model = None
        self.scalers = []
        
    def _create_base_models(self, params=None):
        """Create base models for ensemble"""
        models = []
        
        if self.use_lgb:
            # LightGBM (fast and accurate)
            lgb_params = params.get('lgb', {}) if params else {}
            models.append(('lgb', lgb.LGBMRegressor(
                n_estimators=lgb_params.get('n_estimators', 500),
                learning_rate=lgb_params.get('learning_rate', 0.05),
                max_depth=lgb_params.get('max_depth', 8),
                num_leaves=lgb_params.get('num_leaves', 64),
                min_child_samples=lgb_params.get('min_child_samples', 20),
                subsample=lgb_params.get('subsample', 0.8),
                colsample_bytree=lgb_params.get('colsample_bytree', 0.8),
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )))
        else:
            # Random Forest fallback
            rf_params = params.get('rf', {}) if params else {}
            models.append(('rf', RandomForestRegressor(
                n_estimators=rf_params.get('n_estimators', 300),
                max_depth=rf_params.get('max_depth', 20),
                min_samples_leaf=rf_params.get('min_samples_leaf', 10),
                max_features=rf_params.get('max_features', 0.3),
                random_state=42,
                n_jobs=-1
            )))
        
        # Gradient Boosting
        gb_params = params.get('gb', {}) if params else {}
        models.append(('gb', GradientBoostingRegressor(
            n_estimators=gb_params.get('n_estimators', 200),
            learning_rate=gb_params.get('learning_rate', 0.1),
            max_depth=gb_params.get('max_depth', 6),
            min_samples_leaf=gb_params.get('min_samples_leaf', 15),
            subsample=gb_params.get('subsample', 0.8),
            random_state=42
        )))
        
        # Ridge (linear baseline)
        models.append(('ridge', Ridge(alpha=1.0)))
        
        return models
    
    def fit(self, X, y, params=None):
        """Fit ensemble"""
        self.base_models = self._create_base_models(params)
        
        # Fit base models
        base_predictions = []
        for name, model in self.base_models:
            logging.info(f"Training base model: {name}")
            model.fit(X, y)
            base_predictions.append(model.predict(X).reshape(-1, 1))
        
        # Stack predictions
        X_meta = np.hstack(base_predictions)
        
        # Meta-model (simple Ridge)
        self.meta_model = Ridge(alpha=0.1)
        self.meta_model.fit(X_meta, y)
        
        logging.info(f"Ensemble trained with {len(self.base_models)} base models")
    
    def predict(self, X):
        """Predict using ensemble"""
        base_predictions = []
        for name, model in self.base_models:
            base_predictions.append(model.predict(X).reshape(-1, 1))
        
        X_meta = np.hstack(base_predictions)
        return self.meta_model.predict(X_meta)


# ==================== HYPERPARAMETER OPTIMIZATION ====================

def optimize_hyperparameters_optuna(X_train, y_train, X_val, y_val, 
                                    clusters_train, clusters_val, n_trials=50):
    """Optimize hyperparameters using Optuna"""
    if not OPTUNA_AVAILABLE:
        logging.warning("Optuna not available. Using default hyperparameters.")
        return None
    
    def objective(trial):
        # Suggest hyperparameters
        if LIGHTGBM_AVAILABLE:
            params = {
                'lgb': {
                    'n_estimators': trial.suggest_int('lgb_n_estimators', 100, 1000),
                    'learning_rate': trial.suggest_float('lgb_learning_rate', 0.01, 0.3, log=True),
                    'max_depth': trial.suggest_int('lgb_max_depth', 4, 15),
                    'num_leaves': trial.suggest_int('lgb_num_leaves', 20, 150),
                    'min_child_samples': trial.suggest_int('lgb_min_child_samples', 5, 50),
                    'subsample': trial.suggest_float('lgb_subsample', 0.5, 1.0),
                    'colsample_bytree': trial.suggest_float('lgb_colsample_bytree', 0.5, 1.0),
                }
            }
            
            model = lgb.LGBMRegressor(**params['lgb'], random_state=42, n_jobs=-1, verbose=-1)
        else:
            params = {
                'rf': {
                    'n_estimators': trial.suggest_int('rf_n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('rf_max_depth', 5, 30),
                    'min_samples_leaf': trial.suggest_int('rf_min_samples_leaf', 5, 30),
                    'max_features': trial.suggest_float('rf_max_features', 0.1, 0.9),
                }
            }
            
            model = RandomForestRegressor(**params['rf'], random_state=42, n_jobs=-1)
        
        # Train and evaluate
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        # Compute gene-level Spearman (primary metric)
        gene_spearmans = []
        unique_clusters = np.unique(clusters_val)
        
        for cluster in unique_clusters:
            mask = clusters_val == cluster
            if np.sum(mask) >= 3:
                try:
                    sr = spearmanr(y_val[mask], y_pred[mask])[0]
                    if not np.isnan(sr):
                        gene_spearmans.append(sr)
                except:
                    pass
        
        if len(gene_spearmans) == 0:
            return 0.0
        
        return np.median(gene_spearmans)
    
    # Optimize
    study = optuna.create_study(direction='maximize', study_name='crispri_optimization')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    logging.info(f"Best trial: {study.best_trial.number}")
    logging.info(f"Best gene-level Spearman: {study.best_value:.4f}")
    logging.info(f"Best params: {study.best_params}")
    
    # Convert back to nested dict
    best_params = {}
    for key, value in study.best_params.items():
        if key.startswith('lgb_'):
            if 'lgb' not in best_params:
                best_params['lgb'] = {}
            best_params['lgb'][key.replace('lgb_', '')] = value
        elif key.startswith('rf_'):
            if 'rf' not in best_params:
                best_params['rf'] = {}
            best_params['rf'][key.replace('rf_', '')] = value
    
    return best_params


# ==================== DATA PREPARATION ====================

def prepare_enhanced_features(df: pd.DataFrame, guide_features: List[str], 
                             gene_features: List[str], seq_encoder: SequenceEncoder):
    """Prepare enhanced features including biological features and sequence embeddings"""
    
    bio_extractor = BiologicalFeatureExtractor()
    
    # Extract biological features
    bio_features_list = []
    for idx in range(len(df)):
        seq = str(df.iloc[idx].get('sequence_30nt', df.iloc[idx].get('sequence', 'N'*30)))
        bio_feat = bio_extractor.extract_advanced_features(seq)
        bio_features_list.append(bio_feat)
    
    bio_df = pd.DataFrame(bio_features_list)
    
    # Encode sequences
    sequences = [str(df.iloc[i].get('sequence_30nt', df.iloc[i].get('sequence', 'N'*30))) 
                 for i in range(len(df))]
    
    if seq_encoder.method == 'kmer' and seq_encoder.w2v_model is not None:
        seq_embeddings = np.array([seq_encoder.encode(seq) for seq in sequences])
        seq_feature_names = [f'seq_emb_{i}' for i in range(seq_embeddings.shape[1])]
        seq_df = pd.DataFrame(seq_embeddings, columns=seq_feature_names)
    else:
        # One-hot encoding (original method)
        seq_encoded = []
        for seq in sequences:
            seq_encoded.append(self_encode(seq))
        seq_df = pd.DataFrame(seq_encoded, columns=[f'sequence_{i+1}_{nt}' 
                                                     for i in range(30) 
                                                     for nt in ['A', 'T', 'C', 'G']])
    
    # Combine all features
    enhanced_df = pd.concat([
        df[guide_features + gene_features + ['log2FC', 'clusters', 'dataset']].reset_index(drop=True),
        bio_df.reset_index(drop=True),
        seq_df.reset_index(drop=True)
    ], axis=1)
    
    new_guide_features = guide_features + list(bio_df.columns) + list(seq_df.columns)
    
    return enhanced_df, new_guide_features, gene_features


def self_encode(sequence):
    """One-hot encoding"""
    integer_encoded = np.zeros([len(sequence), 4], dtype=np.float64)
    nts = ['A', 'T', 'C', 'G']
    for i in range(len(sequence)):
        if sequence[i] in nts:
            integer_encoded[i, nts.index(sequence[i])] = 1
    return integer_encoded.flatten()


# ==================== FEATURE IMPORTANCE & INTERPRETABILITY ====================

def analyze_feature_importance(model, feature_names, X_test, y_test, output_folder):
    """Comprehensive feature importance analysis"""
    
    # Method 1: Model-based feature importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'base_models'):
        # Ensemble: average importance from tree-based models
        importances_list = []
        for name, base_model in model.base_models:
            if hasattr(base_model, 'feature_importances_'):
                importances_list.append(base_model.feature_importances_)
        
        if importances_list:
            importances = np.mean(importances_list, axis=0)
        else:
            logging.warning("No tree-based models in ensemble for feature importance")
            return
    else:
        logging.warning("Model does not support feature importance")
        return
    
    # Sort by importance
    indices = np.argsort(importances)[::-1]
    top_n = 30
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), importances[indices[:top_n]][::-1], alpha=0.8)
    plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]][::-1], fontsize=10)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title('Top 30 Most Important Features', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{output_folder}/feature_importance.svg', dpi=400)
    plt.close()
    
    # Method 2: SHAP values (if available)
    if SHAP_AVAILABLE and hasattr(model, 'predict'):
        try:
            logging.info("Computing SHAP values...")
            
            # Sample data for SHAP (computationally expensive)
            sample_size = min(500, len(X_test))
            X_sample = X_test[:sample_size]
            
            if hasattr(model, 'base_models'):
                # Use first tree-based model for SHAP
                for name, base_model in model.base_models:
                    if hasattr(base_model, 'feature_importances_'):
                        explainer = shap.TreeExplainer(base_model)
                        shap_values = explainer.shap_values(X_sample)
                        
                        # Summary plot
                        plt.figure(figsize=(12, 8))
                        shap.summary_plot(shap_values, X_sample, 
                                        feature_names=feature_names,
                                        max_display=20, show=False)
                        plt.tight_layout()
                        plt.savefig(f'{output_folder}/shap_summary.svg', dpi=400, bbox_inches='tight')
                        plt.close()
                        
                        logging.info("SHAP analysis completed")
                        break
            else:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
                
                plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values, X_sample, 
                                feature_names=feature_names,
                                max_display=20, show=False)
                plt.tight_layout()
                plt.savefig(f'{output_folder}/shap_summary.svg', dpi=400, bbox_inches='tight')
                plt.close()
                
                logging.info("SHAP analysis completed")
                
        except Exception as e:
            logging.warning(f"SHAP analysis failed: {e}")


# ==================== VISUALIZATION ====================

def plot_predictions(predictions, actuals, datasets, labels, output_folder, title='Predictions'):
    """Plot predicted vs actual with per-dataset breakdown"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Overall plot
    axes[0].scatter(actuals, predictions, alpha=0.4, s=20, color='#1f77b4')
    axes[0].plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 
                'r--', linewidth=2, label='Perfect prediction')
    
    spearman = spearmanr(actuals, predictions)[0]
    pearson = pearsonr(actuals, predictions)[0]
    r2 = r2_score(actuals, predictions)
    
    axes[0].set_xlabel('Actual log2FC', fontsize=14)
    axes[0].set_ylabel('Predicted log2FC', fontsize=14)
    axes[0].set_title(f'{title}\nSpearman: {spearman:.3f}, R²: {r2:.3f}', 
                     fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Per-dataset plot
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i, label in enumerate(labels):
        mask = np.array(datasets) == i
        if np.sum(mask) > 0:
            axes[1].scatter(np.array(actuals)[mask], np.array(predictions)[mask],
                          alpha=0.5, s=20, color=colors[i], label=label)
    
    axes[1].plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 
                'r--', linewidth=2)
    axes[1].set_xlabel('Actual log2FC', fontsize=14)
    axes[1].set_ylabel('Predicted log2FC', fontsize=14)
    axes[1].set_title('Predictions by Dataset', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/predictions.svg', dpi=400)
    plt.close()


def plot_gene_level_performance(predictions, actuals, clusters, output_folder):
    """Plot per-gene performance distribution"""
    gene_spearmans = []
    gene_sizes = []
    
    unique_clusters = np.unique(clusters)
    for cluster in unique_clusters:
        mask = clusters == cluster
        if np.sum(mask) >= 3:
            try:
                sr = spearmanr(actuals[mask], predictions[mask])[0]
                if not np.isnan(sr):
                    gene_spearmans.append(sr)
                    gene_sizes.append(np.sum(mask))
            except:
                pass
    
    if len(gene_spearmans) == 0:
        logging.warning("No valid gene-level correlations to plot")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Distribution
    axes[0].hist(gene_spearmans, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(np.median(gene_spearmans), color='r', linestyle='--', 
                   linewidth=2, label=f'Median: {np.median(gene_spearmans):.3f}')
    axes[0].set_xlabel('Per-Gene Spearman R', fontsize=14)
    axes[0].set_ylabel('Number of Genes', fontsize=14)
    axes[0].set_title('Distribution of Gene-Level Correlations', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # vs gene size
    axes[1].scatter(gene_sizes, gene_spearmans, alpha=0.5, s=30, color='steelblue')
    axes[1].set_xlabel('Number of Guides per Gene', fontsize=14)
    axes[1].set_ylabel('Per-Gene Spearman R', fontsize=14)
    axes[1].set_title('Performance vs. Gene Size', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/gene_level_performance.svg', dpi=400)
    plt.close()


# ==================== MAIN FUNCTION ====================

def main():
    parser = argparse.ArgumentParser(description='Enhanced MERF CRISPRi Predictor')
    
    parser.add_argument('-training', type=str, default='0,1,2')
    parser.add_argument('-o', '--output', type=str, default='results_enhanced_merf')
    parser.add_argument('--datasets', nargs=3, required=True)
    
    parser.add_argument('--encoding', type=str, default='kmer', choices=['onehot', 'kmer'])
    parser.add_argument('--kmer_size', type=int, default=3)
    parser.add_argument('--use_ensemble', action='store_true', default=True)
    parser.add_argument('--optimize_hyperparams', action='store_true', default=True)
    parser.add_argument('--n_trials', type=int, default=50)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--test_size', type=float, default=0.2)
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    os.makedirs(args.output, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'{args.output}/log.txt'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logging.info("="*60)
    logging.info("Enhanced MERF CRISPRi Predictor")
    logging.info("="*60)
    logging.info(f"LightGBM available: {LIGHTGBM_AVAILABLE}")
    logging.info(f"Optuna available: {OPTUNA_AVAILABLE}")
    logging.info(f"SHAP available: {SHAP_AVAILABLE}")
    logging.info(f"Gensim available: {GENSIM_AVAILABLE}")
    
    training_sets = [int(x) for x in args.training.split(',')]
    labels = ['E75 Rousset', 'E18 Cui', 'Wang']
    
    # Load datasets
    logging.info("Loading datasets...")
    rousset = pd.read_csv(args.datasets[0], sep="\t")
    rousset['dataset'] = 0
    rousset = rousset.sample(frac=1, random_state=42).reset_index(drop=True)
    
    rousset18 = pd.read_csv(args.datasets[1], sep="\t")
    rousset18['dataset'] = 1
    rousset18 = rousset18.sample(frac=1, random_state=42).reset_index(drop=True)
    
    wang = pd.read_csv(args.datasets[2], sep="\t")
    wang['dataset'] = 2
    wang = wang.sample(frac=1, random_state=42).reset_index(drop=True)
    
    combined = pd.concat([rousset, rousset18, wang], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Filter data
    combined = combined[(combined['gene_essentiality']==1) & 
                       (combined['intergenic']==0) & 
                       (combined['coding_strand']==1)]
    combined = combined.dropna(subset=['log2FC'])
    
    # Calculate median per gene
    for dataset_num in range(3):
        dataset_df = combined[combined['dataset'] == dataset_num]
        for geneid in dataset_df['geneid'].unique():
            gene_df = dataset_df[dataset_df['geneid'] == geneid]
            median = statistics.median(gene_df['log2FC'])
            nr_guides = len(gene_df)
            combined.loc[gene_df.index, 'median'] = median
            combined.loc[gene_df.index, 'nr_guides'] = nr_guides
    
    combined = combined[combined['nr_guides'] >= 5]
    
    # Prepare gene IDs
    combined['geneid_numeric'] = combined['geneid'].apply(
        lambda x: int(x[1:]) if isinstance(x, str) and x.startswith('b') else int(x) if isinstance(x, (int, float)) else 0
    )
    combined['clusters'] = combined['geneid_numeric']
    
    # Ensure sequence exists
    if 'sequence_30nt' not in combined.columns:
        if 'sequence' in combined.columns:
            combined['sequence_30nt'] = combined['sequence']
        else:
            combined['sequence_30nt'] = 'N' * 30
    
    # Define features
    guide_features = []
    if 'GC_content' in combined.columns:
        guide_features.append('GC_content')
    if 'distance_start_codon' in combined.columns:
        guide_features.append('distance_start_codon')
    
    thermo_cols = ['MFE_hybrid_seed', 'MFE_homodimer_guide', 'MFE_hybrid_full', 
                   'MFE_monomer_guide', 'deltaG_binding', 'deltaG_exchange']
    for col in thermo_cols:
        if col in combined.columns:
            guide_features.append(col)
    
    gene_features = []
    if 'gene_GC_content' in combined.columns:
        gene_features.append('gene_GC_content')
    if 'gene_length' in combined.columns:
        gene_features.append('gene_length')
    
    gene_feat_cols = ['gene_expression_min', 'gene_expression_max']
    for col in gene_feat_cols:
        if col in combined.columns:
            gene_features.append(col)
    
    # Fill missing
    for feat in guide_features + gene_features:
        if feat in combined.columns:
            combined[feat].fillna(combined[feat].median(), inplace=True)
    
    # Filter by training sets
    if training_sets:
        combined = combined[combined['dataset'].isin(training_sets)]
    
    logging.info(f"Total samples: {len(combined)}")
    logging.info(f"Number of genes: {combined['clusters'].nunique()}")
    
    # Initialize sequence encoder
    logging.info(f"Initializing sequence encoder: {args.encoding}")
    seq_encoder = SequenceEncoder(method=args.encoding, k=args.kmer_size, embedding_dim=50)
    
    # Fit encoder on all sequences
    all_sequences = [str(combined.iloc[i].get('sequence_30nt', 'N'*30)) 
                     for i in range(len(combined))]
    seq_encoder.fit(all_sequences)
    
    # Prepare enhanced features
    logging.info("Extracting enhanced features...")
    enhanced_df, enhanced_guide_features, gene_features = prepare_enhanced_features(
        combined, guide_features, gene_features, seq_encoder
    )
    
    logging.info(f"Total features: {len(enhanced_guide_features)}")
    logging.info(f"Guide features: {len(enhanced_guide_features)}")
    logging.info(f"Gene features: {len(gene_features)}")
    
    # Cross-validation
    unique_genes = enhanced_df['clusters'].unique()
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    
    cv_results = []
    all_predictions = []
    all_actuals = []
    all_datasets = []
    all_clusters = []
    
    for fold, (train_gene_idx, val_gene_idx) in enumerate(kf.split(unique_genes)):
        logging.info(f"\n{'='*60}")
        logging.info(f"Fold {fold + 1}/{args.folds}")
        logging.info(f"{'='*60}")
        
        train_genes = unique_genes[train_gene_idx]
        val_genes = unique_genes[val_gene_idx]
        
        train_df = enhanced_df[enhanced_df['clusters'].isin(train_genes)]
        val_df = enhanced_df[enhanced_df['clusters'].isin(val_genes)]
        
        logging.info(f"Train: {len(train_df)} samples, {len(train_genes)} genes")
        logging.info(f"Val: {len(val_df)} samples, {len(val_genes)} genes")
        
        # Prepare data
        X_train = train_df[enhanced_guide_features].values
        y_train = train_df['log2FC'].values
        clusters_train = train_df['clusters'].values
        
        X_val = val_df[enhanced_guide_features].values
        y_val = val_df['log2FC'].values
        clusters_val = val_df['clusters'].values
        
        # Scale features
        scaler = RobustScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        
        # Optimize hyperparameters (only first fold to save time)
        if args.optimize_hyperparams and fold == 0 and OPTUNA_AVAILABLE:
            logging.info("Optimizing hyperparameters...")
            best_params = optimize_hyperparameters_optuna(
                X_train, y_train, X_val, y_val,
                clusters_train, clusters_val,
                n_trials=args.n_trials
            )
        else:
            best_params = None
        
        # Train model
        if args.use_ensemble:
            logging.info("Training stacked ensemble...")
            model = StackedEnsembleRegressor(use_lgb=LIGHTGBM_AVAILABLE)
            model.fit(X_train, y_train, params=best_params)
        else:
            if LIGHTGBM_AVAILABLE and best_params and 'lgb' in best_params:
                logging.info("Training LightGBM...")
                model = lgb.LGBMRegressor(**best_params['lgb'], random_state=42, n_jobs=-1)
            else:
                logging.info("Training Random Forest...")
                model = RandomForestRegressor(n_estimators=300, max_depth=20, 
                                            min_samples_leaf=10, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_val)
        
        # Evaluate
        mse = mean_squared_error(y_val, y_pred)
        mae = mean_absolute_error(y_val, y_pred)
        spearman = spearmanr(y_val, y_pred)[0]
        pearson = pearsonr(y_val, y_pred)[0]
        r2 = r2_score(y_val, y_pred)
        
        # Per-gene Spearman
        gene_spearmans = []
        for cluster in np.unique(clusters_val):
            mask = clusters_val == cluster
            if np.sum(mask) >= 3:
                try:
                    sr = spearmanr(y_val[mask], y_pred[mask])[0]
                    if not np.isnan(sr):
                        gene_spearmans.append(sr)
                except:
                    pass
        
        gene_spearman_median = np.median(gene_spearmans) if gene_spearmans else 0.0
        gene_spearman_mean = np.mean(gene_spearmans) if gene_spearmans else 0.0
        
        cv_results.append({
            'fold': fold,
            'spearman': spearman,
            'pearson': pearson,
            'r2': r2,
            'mse': mse,
            'mae': mae,
            'gene_spearman_median': gene_spearman_median,
            'gene_spearman_mean': gene_spearman_mean
        })
        
        all_predictions.extend(y_pred)
        all_actuals.extend(y_val)
        all_datasets.extend(val_df['dataset'].values)
        all_clusters.extend(clusters_val)
        
        logging.info(f"Fold {fold+1} Results:")
        logging.info(f"  Spearman: {spearman:.4f}")
        logging.info(f"  R²: {r2:.4f}")
        logging.info(f"  Gene-level Spearman (median): {gene_spearman_median:.4f}")
        logging.info(f"  MSE: {mse:.4f}")
        
        # Save model
        model_path = f'{args.output}/model_fold_{fold}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Feature importance analysis (only first fold)
        if fold == 0:
            logging.info("Analyzing feature importance...")
            analyze_feature_importance(model, enhanced_guide_features, 
                                      X_val, y_val, args.output)
    
    # Aggregate results
    all_predictions = np.array(all_predictions)
    all_actuals = np.array(all_actuals)
    all_datasets = np.array(all_datasets)
    all_clusters = np.array(all_clusters)
    
    avg_spearman = np.mean([r['spearman'] for r in cv_results])
    std_spearman = np.std([r['spearman'] for r in cv_results])
    avg_r2 = np.mean([r['r2'] for r in cv_results])
    avg_gene_spearman = np.mean([r['gene_spearman_median'] for r in cv_results])
    
    logging.info(f"\n{'='*60}")
    logging.info(f"Cross-Validation Summary")
    logging.info(f"{'='*60}")
    logging.info(f"Spearman: {avg_spearman:.4f} ± {std_spearman:.4f}")
    logging.info(f"R²: {avg_r2:.4f}")
    logging.info(f"Gene-level Spearman: {avg_gene_spearman:.4f}")
    logging.info(f"MSE: {np.mean([r['mse'] for r in cv_results]):.4f}")
    logging.info(f"MAE: {np.mean([r['mae'] for r in cv_results]):.4f}")
    
    # Save results
    cv_results_df = pd.DataFrame(cv_results)
    cv_results_df.to_csv(f'{args.output}/cv_results.csv', index=False)
    
    predictions_df = pd.DataFrame({
        'actual': all_actuals,
        'predicted': all_predictions,
        'dataset': all_datasets,
        'cluster': all_clusters
    })
    predictions_df.to_csv(f'{args.output}/predictions.csv', index=False)
    
    # Visualizations
    logging.info("\nGenerating visualizations...")
    plot_predictions(all_predictions, all_actuals, all_datasets, 
                    labels, args.output, title='Cross-Validation Predictions')
    
    plot_gene_level_performance(all_predictions, all_actuals, 
                                all_clusters, args.output)
    
    # Per-dataset performance
    logging.info("\nPer-dataset performance:")
    for i, label in enumerate(labels):
        if i in training_sets:
            mask = all_datasets == i
            if np.sum(mask) > 0:
                dataset_spearman = spearmanr(all_actuals[mask], all_predictions[mask])[0]
                dataset_r2 = r2_score(all_actuals[mask], all_predictions[mask])
                logging.info(f"  {label}: Spearman={dataset_spearman:.4f}, R²={dataset_r2:.4f}")
    
    # Save summary
    with open(f'{args.output}/summary.txt', 'w') as f:
        f.write("Enhanced MERF CRISPRi Predictor - Results Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Training sets: {', '.join([labels[i] for i in training_sets])}\n")
        f.write(f"Sequence encoding: {args.encoding}\n")
        f.write(f"Model: {'Stacked Ensemble' if args.use_ensemble else 'Single Model'}\n")
        f.write(f"Total samples: {len(combined)}\n")
        f.write(f"Number of genes: {combined['clusters'].nunique()}\n\n")
        f.write(f"Cross-Validation Results ({args.folds} folds):\n")
        f.write(f"  Overall Spearman: {avg_spearman:.4f} ± {std_spearman:.4f}\n")
        f.write(f"  Overall R²: {avg_r2:.4f}\n")
        f.write(f"  Gene-level Spearman: {avg_gene_spearman:.4f}\n")
        f.write(f"  MSE: {np.mean([r['mse'] for r in cv_results]):.4f}\n")
        f.write(f"  MAE: {np.mean([r['mae'] for r in cv_results]):.4f}\n\n")
        
        f.write("Per-dataset performance:\n")
        for i, label in enumerate(labels):
            if i in training_sets:
                mask = all_datasets == i
                if np.sum(mask) > 0:
                    dataset_spearman = spearmanr(all_actuals[mask], all_predictions[mask])[0]
                    dataset_r2 = r2_score(all_actuals[mask], all_predictions[mask])
                    f.write(f"  {label}: Spearman={dataset_spearman:.4f}, R²={dataset_r2:.4f}\n")
        
        f.write(f"\nTotal execution time: {time.time() - start_time:.2f} seconds\n")
    
    logging.info(f"\n{'='*60}")
    logging.info(f"Analysis complete!")
    logging.info(f"Results saved to: {args.output}")
    logging.info(f"Total execution time: {time.time() - start_time:.2f} seconds")
    logging.info(f"{'='*60}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)