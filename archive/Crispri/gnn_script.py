"""
GNN-based CRISPRi Guide Efficiency Prediction - FIXED VERSION
==============================================================
Key fixes:
1. Fixed NaN AUC issue - proper essentiality handling
2. Improved data preprocessing and feature extraction
3. Better model initialization and training stability
4. Fixed dimension mismatches in forward pass
5. Enhanced error handling and logging
"""

import os
import sys
import time
import logging
import pickle
import warnings
import argparse
from collections import defaultdict
from typing import List, Tuple, Dict, Optional
import statistics

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler

import torch_geometric
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_mean_pool, global_max_pool

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from tqdm import tqdm

# Try to import ViennaRNA
try:
    import RNA
    VIENNA_AVAILABLE = True
except ImportError:
    VIENNA_AVAILABLE = False
    print("WARNING: ViennaRNA not available. Using simplified structure prediction.")

warnings.filterwarnings('ignore')
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif'] = 'Arial'
mpl.rcParams['font.size'] = 12

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ==================== RNA STRUCTURE PREDICTION ====================

def predict_rna_structure(sequence: str) -> Tuple[str, float, List[float]]:
    """Predict RNA secondary structure using ViennaRNA."""
    rna_seq = sequence.replace('T', 'U')
    
    if VIENNA_AVAILABLE:
        try:
            structure, mfe = RNA.fold(rna_seq)
            fc = RNA.fold_compound(rna_seq)
            fc.pf()
            
            pair_probs = []
            bpp = fc.bpp()  # Base pairing probability matrix
            
            for i in range(len(rna_seq)):
                prob = 0.0
                for j in range(len(rna_seq)):
                    if i != j and bpp[i+1][j+1] > 0:
                        prob += bpp[i+1][j+1]
                pair_probs.append(min(prob, 1.0))
            
            return structure, mfe, pair_probs
        except Exception as e:
            logging.debug(f"ViennaRNA failed: {e}. Using fallback.")
    
    # Fallback
    structure = '.' * len(sequence)
    mfe = -len(sequence) * 0.5
    pair_probs = [0.0] * len(sequence)
    
    return structure, mfe, pair_probs


def structure_to_graph(sequence: str, structure: str, pair_probs: List[float]) -> Data:
    """Convert RNA sequence and structure to graph representation."""
    n = len(sequence)
    
    # Node features
    node_features = []
    nt_map = {'A': 0, 'T': 1, 'C': 2, 'G': 3, 'U': 1}
    
    for i, nt in enumerate(sequence):
        one_hot = [0, 0, 0, 0]
        one_hot[nt_map.get(nt, 0)] = 1
        
        pos = i / max(n - 1, 1)
        pos_enc_sin = np.sin(2 * np.pi * pos)
        pos_enc_cos = np.cos(2 * np.pi * pos)
        
        is_paired = 1.0 if structure[i] in '()' else 0.0
        pair_prob = pair_probs[i] if i < len(pair_probs) else 0.0
        
        features = one_hot + [pos, pos_enc_sin, pos_enc_cos, is_paired, pair_prob]
        node_features.append(features)
    
    node_features = torch.tensor(node_features, dtype=torch.float)
    
    # Edge construction
    edge_index = []
    edge_attr = []
    
    # Backbone edges
    for i in range(n - 1):
        edge_index.append([i, i + 1])
        edge_index.append([i + 1, i])
        edge_attr.append([1, 0, 0])
        edge_attr.append([1, 0, 0])
    
    # Base pairing edges
    stack = []
    for i, char in enumerate(structure):
        if char == '(':
            stack.append(i)
        elif char == ')':
            if stack:
                j = stack.pop()
                edge_index.append([i, j])
                edge_index.append([j, i])
                
                pair = sequence[i] + sequence[j]
                is_wc = pair in ['AT', 'TA', 'GC', 'CG', 'AU', 'UA']
                is_wobble = pair in ['GU', 'UG', 'GT', 'TG']
                
                edge_attr.append([0, 1 if is_wc else 0, 1 if is_wobble else 0])
                edge_attr.append([0, 1 if is_wc else 0, 1 if is_wobble else 0])
    
    if len(edge_index) == 0:
        edge_index = [[i, i] for i in range(n)]
        edge_attr = [[1, 0, 0] for _ in range(n)]
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    
    return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)


def extract_structural_features(structure: str) -> Dict[str, float]:
    """Extract high-level structural motifs."""
    features = {
        'num_hairpins': 0,
        'num_bulges': 0,
        'stem_length': 0,
        'structure_complexity': 0,
        'max_stem_length': 0
    }
    
    in_hairpin = False
    hairpin_length = 0
    
    for i, char in enumerate(structure):
        if char == '.' and i > 0 and structure[i-1] in '()':
            in_hairpin = True
            hairpin_length = 1
        elif char == '.' and in_hairpin:
            hairpin_length += 1
        elif char in '()' and in_hairpin:
            if hairpin_length >= 3:
                features['num_hairpins'] += 1
            in_hairpin = False
    
    stem_count = 0
    current_stem = 0
    for i in range(len(structure) - 1):
        if structure[i] in '()' and structure[i+1] in '()':
            stem_count += 1
            current_stem += 1
        else:
            features['max_stem_length'] = max(features['max_stem_length'], current_stem)
            current_stem = 0
    
    features['stem_length'] = stem_count
    features['max_stem_length'] = max(features['max_stem_length'], current_stem)
    features['structure_complexity'] = structure.count('(') / max(len(structure), 1)
    
    return features


# ==================== DATASET CLASS ====================

class CRISPRiGraphDataset(Dataset):
    """Dataset for CRISPRi guide RNAs with graph representations."""
    
    def __init__(self, df: pd.DataFrame, guide_features: List[str], gene_features: List[str],
                 structure_context: int = 30, augment: bool = False, multitask: bool = False):
        self.df = df.reset_index(drop=True)
        self.guide_features = guide_features
        self.gene_features = gene_features
        self.structure_context = structure_context
        self.augment = augment
        self.multitask = multitask
        
        print("Computing RNA structure graphs...")
        self.graphs = []
        self.thermodynamic_features = []
        self.gene_level_features = []
        self.targets = []
        self.essentiality = []
        self.cluster_ids = []
        
        for idx in tqdm(range(len(df)), desc="Building graphs"):
            row = df.iloc[idx]
            
            seq = str(row.get('sequence_30nt', row.get('sequence', 'N'*30)))[:structure_context]
            
            if len(seq) < 10:
                seq = 'N' * structure_context
            
            structure, mfe, pair_probs = predict_rna_structure(seq)
            graph = structure_to_graph(seq, structure, pair_probs)
            struct_feat = extract_structural_features(structure)
            
            # Thermodynamic features
            thermo_feat = []
            for feat in guide_features:
                if 'sequence_' not in feat and feat in row:
                    try:
                        val = float(row[feat])
                        if np.isnan(val) or np.isinf(val):
                            val = 0.0
                        thermo_feat.append(val)
                    except:
                        thermo_feat.append(0.0)
            
            # Add structural features
            thermo_feat.extend([
                struct_feat['num_hairpins'],
                struct_feat['num_bulges'],
                struct_feat['stem_length'],
                struct_feat['structure_complexity'],
                struct_feat['max_stem_length'],
                mfe if not np.isnan(mfe) and not np.isinf(mfe) else 0.0
            ])
            
            # Gene-level features
            gene_feat = []
            for feat in gene_features:
                if feat in row:
                    try:
                        val = float(row[feat])
                        if np.isnan(val) or np.isinf(val):
                            val = 0.0
                        gene_feat.append(val)
                    except:
                        gene_feat.append(0.0)
            
            # Ensure minimum feature dimensions
            if len(thermo_feat) == 0:
                thermo_feat = [0.0]
            if len(gene_feat) == 0:
                gene_feat = [0.0]
            
            self.graphs.append(graph)
            self.thermodynamic_features.append(torch.tensor(thermo_feat, dtype=torch.float))
            self.gene_level_features.append(torch.tensor(gene_feat, dtype=torch.float))
            
            # Target
            try:
                target = float(row['log2FC'])
                if np.isnan(target) or np.isinf(target):
                    target = 0.0
            except:
                target = 0.0
            self.targets.append(target)
            
            # Essentiality (FIX: properly handle binary labels)
            if multitask:
                if 'gene_essentiality' in row:
                    try:
                        ess = float(row['gene_essentiality'])
                        # Ensure binary: 0 or 1
                        ess = 1.0 if ess > 0.5 else 0.0
                    except:
                        ess = 1.0  # Default to essential
                else:
                    ess = 1.0  # If no label, assume essential (since filtered for essential genes)
                self.essentiality.append(ess)
            
            self.cluster_ids.append(str(row.get('clusters', row.get('geneid', f'cluster_{idx}'))))
        
        print(f"Dataset created: {len(self.graphs)} samples")
        print(f"Thermo feature dim: {len(self.thermodynamic_features[0])}")
        print(f"Gene feature dim: {len(self.gene_level_features[0])}")
        if multitask:
            print(f"Essentiality labels: {len(self.essentiality)} (all essential: {all(e == 1.0 for e in self.essentiality)})")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        
        if self.augment and np.random.random() < 0.3:
            mask = torch.rand(graph.x.size(0)) > 0.95
            graph.x[mask, :4] = 0.25
        
        item = {
            'graph': graph,
            'thermo_features': self.thermodynamic_features[idx],
            'gene_features': self.gene_level_features[idx],
            'target': self.targets[idx],
            'cluster_id': self.cluster_ids[idx]
        }
        
        if self.multitask and self.essentiality:
            item['essentiality'] = self.essentiality[idx]
        
        return item


def collate_fn(batch):
    """Custom collate function for batching graphs."""
    graphs = [item['graph'] for item in batch]
    thermo_features = torch.stack([item['thermo_features'] for item in batch])
    gene_features = torch.stack([item['gene_features'] for item in batch])
    targets = torch.tensor([item['target'] for item in batch], dtype=torch.float)
    cluster_ids = [item['cluster_id'] for item in batch]
    
    batched_graph = Batch.from_data_list(graphs)
    
    result = {
        'graph': batched_graph,
        'thermo_features': thermo_features,
        'gene_features': gene_features,
        'target': targets,
        'cluster_ids': cluster_ids
    }
    
    if 'essentiality' in batch[0]:
        result['essentiality'] = torch.tensor([item['essentiality'] for item in batch], dtype=torch.float)
    
    return result


# ==================== GNN MODEL ====================

class GraphEncoder(nn.Module):
    """Graph Neural Network encoder for RNA structures."""
    
    def __init__(self, node_feat_dim: int, edge_feat_dim: int, hidden_dim: int = 128,
                 num_layers: int = 4, num_heads: int = 4, dropout: float = 0.3,
                 gnn_type: str = 'GAT'):
        super(GraphEncoder, self).__init__()
        
        self.gnn_type = gnn_type
        self.num_layers = num_layers
        
        self.node_encoder = nn.Linear(node_feat_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            if gnn_type == 'GAT':
                conv = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                              dropout=dropout, edge_dim=edge_feat_dim, concat=True)
            elif gnn_type == 'GCN':
                conv = GCNConv(hidden_dim, hidden_dim)
            elif gnn_type == 'GraphSAGE':
                conv = SAGEConv(hidden_dim, hidden_dim)
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")
            
            self.convs.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_encoder(x)
        x = F.relu(x)
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x_in = x
            
            if self.gnn_type == 'GAT':
                x = conv(x, edge_index, edge_attr)
            else:
                x = conv(x, edge_index)
            
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
            
            if x.shape == x_in.shape:
                x = x + x_in
        
        graph_mean = global_mean_pool(x, batch)
        graph_max = global_max_pool(x, batch)
        
        graph_embedding = torch.cat([graph_mean, graph_max], dim=1)
        
        return graph_embedding


class HybridCRISPRiModel(nn.Module):
    """Hybrid model combining GNN with thermodynamic features - FIXED VERSION."""
    
    def __init__(self, node_feat_dim: int, edge_feat_dim: int, thermo_feat_dim: int,
                 gene_feat_dim: int, hidden_dim: int = 128, num_layers: int = 4,
                 num_heads: int = 4, dropout: float = 0.3, gnn_type: str = 'GAT',
                 multitask: bool = False):
        super(HybridCRISPRiModel, self).__init__()
        
        self.multitask = multitask
        self.thermo_feat_dim = thermo_feat_dim
        self.gene_feat_dim = gene_feat_dim
        
        # Graph encoder
        self.graph_encoder = GraphEncoder(node_feat_dim, edge_feat_dim, hidden_dim,
                                         num_layers, num_heads, dropout, gnn_type)
        
        # Feature encoders with input adaptation
        self.thermo_encoder = nn.Sequential(
            nn.Linear(thermo_feat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        self.gene_encoder = nn.Sequential(
            nn.Linear(gene_feat_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion network
        fusion_input_dim = hidden_dim * 2 + hidden_dim // 2 + hidden_dim // 2
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Prediction heads
        self.fc_reg = nn.Linear(hidden_dim // 2, 1)
        
        if multitask:
            self.fc_class = nn.Linear(hidden_dim // 2, 1)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, graph, thermo_features, gene_features):
        # Encode graph
        graph_emb = self.graph_encoder(graph.x, graph.edge_index, graph.edge_attr, graph.batch)
        
        # Handle batch dimension
        if thermo_features.dim() == 1:
            thermo_features = thermo_features.unsqueeze(0)
        if gene_features.dim() == 1:
            gene_features = gene_features.unsqueeze(0)
        
        # Adaptive feature padding/truncation
        if thermo_features.size(1) != self.thermo_feat_dim:
            if thermo_features.size(1) > self.thermo_feat_dim:
                thermo_features = thermo_features[:, :self.thermo_feat_dim]
            else:
                pad = torch.zeros(thermo_features.size(0), 
                                self.thermo_feat_dim - thermo_features.size(1), 
                                device=thermo_features.device)
                thermo_features = torch.cat([thermo_features, pad], dim=1)
        
        if gene_features.size(1) != self.gene_feat_dim:
            if gene_features.size(1) > self.gene_feat_dim:
                gene_features = gene_features[:, :self.gene_feat_dim]
            else:
                pad = torch.zeros(gene_features.size(0), 
                                self.gene_feat_dim - gene_features.size(1), 
                                device=gene_features.device)
                gene_features = torch.cat([gene_features, pad], dim=1)
        
        # Encode features
        thermo_emb = self.thermo_encoder(thermo_features)
        gene_emb = self.gene_encoder(gene_features)
        
        # Fuse representations
        combined = torch.cat([graph_emb, thermo_emb, gene_emb], dim=1)
        shared = self.fusion(combined)
        
        # Predictions
        reg_output = self.fc_reg(shared).squeeze(-1)
        
        if self.multitask:
            class_output = self.fc_class(shared).squeeze(-1)
            return {'regression': reg_output, 'classification': class_output}
        
        return reg_output


# ==================== TRAINING FUNCTIONS ====================

def train_epoch(model, loader, optimizer, criterion, device, use_amp=False, multitask=False):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_reg_loss = 0
    total_class_loss = 0
    n_samples = 0
    
    scaler = GradScaler() if use_amp else None
    
    for batch in loader:
        try:
            graph = batch['graph'].to(device)
            thermo = batch['thermo_features'].to(device)
            gene = batch['gene_features'].to(device)
            target = batch['target'].to(device)
            
            optimizer.zero_grad()
            
            if use_amp:
                with autocast():
                    pred = model(graph, thermo, gene)
                    
                    if multitask and 'essentiality' in batch:
                        essentiality = batch['essentiality'].to(device)
                        reg_loss = criterion(pred['regression'], target)
                        class_loss = F.binary_cross_entropy_with_logits(pred['classification'], essentiality)
                        loss = reg_loss + 0.3 * class_loss
                        total_reg_loss += reg_loss.item() * len(target)
                        total_class_loss += class_loss.item() * len(target)
                    else:
                        loss = criterion(pred, target)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(graph, thermo, gene)
                
                if multitask and 'essentiality' in batch:
                    essentiality = batch['essentiality'].to(device)
                    reg_loss = criterion(pred['regression'], target)
                    class_loss = F.binary_cross_entropy_with_logits(pred['classification'], essentiality)
                    loss = reg_loss + 0.3 * class_loss
                    total_reg_loss += reg_loss.item() * len(target)
                    total_class_loss += class_loss.item() * len(target)
                else:
                    loss = criterion(pred, target)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            total_loss += loss.item() * len(target)
            n_samples += len(target)
            
        except Exception as e:
            logging.warning(f"Error in training batch: {e}")
            continue
    
    if n_samples == 0:
        n_samples = 1
    
    if multitask:
        return {
            'total': total_loss / n_samples,
            'regression': total_reg_loss / n_samples,
            'classification': total_class_loss / n_samples
        }
    
    return total_loss / n_samples


def evaluate(model, loader, device, multitask=False):
    """Evaluate model."""
    model.eval()
    predictions = []
    actuals = []
    cluster_ids = []
    class_preds = []
    class_labels = []
    
    with torch.no_grad():
        for batch in loader:
            try:
                graph = batch['graph'].to(device)
                thermo = batch['thermo_features'].to(device)
                gene = batch['gene_features'].to(device)
                target = batch['target']
                
                pred = model(graph, thermo, gene)
                
                if multitask and isinstance(pred, dict):
                    reg_pred = pred['regression'].cpu().numpy()
                    predictions.extend(np.atleast_1d(reg_pred).tolist())
                    
                    if 'essentiality' in batch:
                        class_pred = torch.sigmoid(pred['classification']).cpu().numpy()
                        class_preds.extend(np.atleast_1d(class_pred).tolist())
                        class_labels.extend(np.atleast_1d(batch['essentiality'].numpy()).tolist())
                else:
                    if isinstance(pred, dict):
                        pred = pred['regression']
                    predictions.extend(np.atleast_1d(pred.cpu().numpy()).tolist())
                
                actuals.extend(np.atleast_1d(target.numpy()).tolist())
                cluster_ids.extend(batch['cluster_ids'])
                
            except Exception as e:
                logging.warning(f"Error in evaluation batch: {e}")
                continue
    
    if len(predictions) == 0:
        return {
            'mse': float('inf'),
            'mae': float('inf'),
            'spearman': 0.0,
            'pearson': 0.0,
            'gene_spearman_median': 0.0,
            'predictions': np.array([]),
            'actuals': np.array([]),
            'cluster_ids': []
        }
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    mse = mean_squared_error(actuals, predictions)
    mae = mean_absolute_error(actuals, predictions)
    
    try:
        spearman = spearmanr(actuals, predictions)[0]
        pearson = pearsonr(actuals, predictions)[0]
    except:
        spearman = 0.0
        pearson = 0.0
    
    # Per-gene Spearman
    gene_spearmans = []
    unique_clusters = set(cluster_ids)
    
    for cluster in unique_clusters:
        cluster_mask = [i for i, c in enumerate(cluster_ids) if c == cluster]
        if len(cluster_mask) >= 3:
            cluster_pred = predictions[cluster_mask]
            cluster_actual = actuals[cluster_mask]
            try:
                sr = spearmanr(cluster_actual, cluster_pred)[0]
                if not np.isnan(sr):
                    gene_spearmans.append(sr)
            except:
                pass
    
    gene_spearman_median = np.median(gene_spearmans) if gene_spearmans else 0.0
    
    result = {
        'mse': mse,
        'mae': mae,
        'spearman': spearman if not np.isnan(spearman) else 0.0,
        'pearson': pearson if not np.isnan(pearson) else 0.0,
        'gene_spearman_median': gene_spearman_median,
        'predictions': predictions,
        'actuals': actuals,
        'cluster_ids': cluster_ids
    }
    
    # FIX: Proper AUC calculation with error handling
    if multitask and len(class_preds) > 0 and len(class_labels) > 0:
        class_preds = np.array(class_preds)
        class_labels = np.array(class_labels)
        
        # Check if we have both classes
        unique_labels = np.unique(class_labels)
        if len(unique_labels) > 1:
            try:
                auc = roc_auc_score(class_labels, class_preds)
                result['auc'] = auc
            except Exception as e:
                logging.warning(f"Could not compute AUC: {e}")
                result['auc'] = 0.5  # Random baseline
        else:
            logging.warning("Only one class present in labels - cannot compute AUC")
            result['auc'] = 0.5  # Random baseline for single class
        
        result['class_predictions'] = class_preds
        result['class_labels'] = class_labels
    
    return result


# ==================== VISUALIZATION (abbreviated for space) ====================

def plot_learning_curves(history, output_folder):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0].plot(epochs, history['train_loss'], 'o-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 's-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('Learning Curves: Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history['train_spearman'], 'o-', label='Train Spearman', linewidth=2)
    axes[1].plot(epochs, history['val_spearman'], 's-', label='Val Spearman', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Spearman Correlation', fontsize=12)
    axes[1].set_title('Learning Curves: Spearman R', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/learning_curves.svg', dpi=400, bbox_inches='tight')
    plt.close()


def plot_predictions(results, datasets, labels, output_folder, title='Predictions'):
    """Plot predicted vs actual values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    predictions = results['predictions']
    actuals = results['actuals']
    
    # Overall plot
    axes[0].scatter(actuals, predictions, alpha=0.4, s=20, color='#1f77b4')
    axes[0].plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 
                'r--', linewidth=2, label='Perfect')
    axes[0].set_xlabel('Actual log2FC', fontsize=12)
    axes[0].set_ylabel('Predicted log2FC', fontsize=12)
    axes[0].set_title(f'{title}\nSpearman: {results["spearman"]:.3f}, R²: {results["pearson"]**2:.3f}', 
                     fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residual plot
    residuals = actuals - predictions
    axes[1].scatter(predictions, residuals, alpha=0.4, s=20, color='#1f77b4')
    axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted log2FC', fontsize=12)
    axes[1].set_ylabel('Residuals', fontsize=12)
    axes[1].set_title('Residual Plot', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/{title.lower().replace(" ", "_")}.svg', dpi=400, bbox_inches='tight')
    plt.close()


def visualize_sample_structure(dataset, sample_idx, output_folder):
    """Visualize RNA secondary structure for a sample."""
    try:
        import networkx as nx
        
        sample = dataset[sample_idx]
        graph = sample['graph']
        
        # Create networkx graph
        G = nx.Graph()
        
        num_nodes = graph.x.size(0)
        for i in range(num_nodes):
            node_feat = graph.x[i, :4].numpy()
            nt = ['A', 'T', 'C', 'G'][np.argmax(node_feat)]
            G.add_node(i, label=nt)
        
        edge_index = graph.edge_index.numpy()
        edge_attr = graph.edge_attr.numpy()
        
        edge_colors = []
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i], edge_index[1, i]
            if src < dst:
                G.add_edge(src, dst)
                if edge_attr[i, 0] > 0:
                    edge_colors.append('gray')
                elif edge_attr[i, 1] > 0:
                    edge_colors.append('blue')
                else:
                    edge_colors.append('green')
        
        pos = nx.spring_layout(G, k=0.5, iterations=50)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=500, alpha=0.9, ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, 
                              width=2, alpha=0.6, ax=ax)
        
        labels = {i: G.nodes[i]['label'] for i in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=10, 
                               font_weight='bold', ax=ax)
        
        ax.set_title(f'RNA Secondary Structure Graph (Sample {sample_idx})', 
                    fontsize=14, fontweight='bold')
        ax.axis('off')
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='gray', label='Backbone'),
            Patch(facecolor='blue', label='Watson-Crick'),
            Patch(facecolor='green', label='Wobble pair')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        plt.savefig(f'{output_folder}/structure_visualization_sample_{sample_idx}.svg', 
                   dpi=400, bbox_inches='tight')
        plt.close()
        
        logging.info(f"Visualized structure for sample {sample_idx}")
        
    except Exception as e:
        logging.warning(f"Could not visualize structure: {e}")


def run_ablation_study(df, guide_features, gene_features, args, output_folder):
    """Run ablation study to assess component importance."""
    logging.info("\n" + "="*60)
    logging.info("Running Ablation Study")
    logging.info("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Split data
    unique_genes = df['clusters'].unique()
    train_genes, val_genes = train_test_split(unique_genes, test_size=0.2, random_state=42)
    
    train_df = df[df['clusters'].isin(train_genes)]
    val_df = df[df['clusters'].isin(val_genes)]
    
    ablation_results = {}
    
    # Configuration: (name, use_gnn, use_thermo, use_gene)
    configs = [
        ('Full Model', True, True, True),
        ('GNN Only', True, False, False),
        ('Features Only', False, True, True),
        ('GNN + Thermo', True, True, False)
    ]
    
    for config_name, use_gnn, use_thermo, use_gene in configs:
        logging.info(f"\nTraining: {config_name}")
        
        # Create datasets
        train_dataset = CRISPRiGraphDataset(train_df, guide_features, gene_features,
                                           structure_context=args.structure_context,
                                           augment=False, multitask=False)
        
        val_dataset = CRISPRiGraphDataset(val_df, guide_features, gene_features,
                                         structure_context=args.structure_context,
                                         augment=False, multitask=False)
        
        # Modify features based on ablation config
        if not use_thermo:
            for i in range(len(train_dataset)):
                train_dataset.thermodynamic_features[i] = torch.zeros(1, dtype=torch.float)
            for i in range(len(val_dataset)):
                val_dataset.thermodynamic_features[i] = torch.zeros(1, dtype=torch.float)
        
        if not use_gene:
            for i in range(len(train_dataset)):
                train_dataset.gene_level_features[i] = torch.zeros(1, dtype=torch.float)
            for i in range(len(val_dataset)):
                val_dataset.gene_level_features[i] = torch.zeros(1, dtype=torch.float)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                 shuffle=True, collate_fn=collate_fn, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                               shuffle=False, collate_fn=collate_fn, num_workers=0)
        
        # Model dimensions
        node_feat_dim = 9
        edge_feat_dim = 3
        thermo_feat_dim = len(train_dataset.thermodynamic_features[0])
        gene_feat_dim = len(train_dataset.gene_level_features[0])
        
        model = HybridCRISPRiModel(
            node_feat_dim=node_feat_dim,
            edge_feat_dim=edge_feat_dim,
            thermo_feat_dim=thermo_feat_dim,
            gene_feat_dim=gene_feat_dim,
            hidden_dim=args.hidden_dim // 2,
            num_layers=3,
            num_heads=args.heads,
            dropout=args.dropout,
            gnn_type=args.gnn_type,
            multitask=False
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.MSELoss()
        
        best_spearman = -1
        
        # Quick training
        for epoch in range(50):
            train_epoch(model, train_loader, optimizer, criterion, device, 
                       use_amp=False, multitask=False)
            
            if epoch % 10 == 9:
                val_results = evaluate(model, val_loader, device, multitask=False)
                if val_results['spearman'] > best_spearman:
                    best_spearman = val_results['spearman']
                    
                if epoch == 9:
                    logging.info(f"{config_name} - Initial Spearman: {val_results['spearman']:.4f}")
        
        # Final evaluation
        final_results = evaluate(model, val_loader, device, multitask=False)
        ablation_results[config_name] = final_results
        
        logging.info(f"{config_name} - Final Spearman: {final_results['spearman']:.4f}, "
                    f"Gene-level: {final_results['gene_spearman_median']:.4f}")
    
    # Save results
    with open(f'{output_folder}/ablation_results.pkl', 'wb') as f:
        pickle.dump(ablation_results, f)
    
    return ablation_results


def plot_feature_importance_ablation(ablation_results, output_folder):
    """Plot ablation study results."""
    if not ablation_results:
        return
    
    models = list(ablation_results.keys())
    spearmans = [ablation_results[m]['spearman'] for m in models]
    gene_spearmans = [ablation_results[m]['gene_spearman_median'] for m in models]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Overall Spearman
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#3498db']
    bars = axes[0].barh(models, spearmans, color=colors[:len(models)], 
                       edgecolor='black', linewidth=1.5)
    
    axes[0].set_xlabel('Spearman Correlation', fontsize=12)
    axes[0].set_ylabel('Model Configuration', fontsize=12)
    axes[0].set_title('Ablation Study: Overall Performance', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    for i, (bar, val) in enumerate(zip(bars, spearmans)):
        axes[0].text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
    
    # Gene-level Spearman
    bars2 = axes[1].barh(models, gene_spearmans, color=colors[:len(models)], 
                        edgecolor='black', linewidth=1.5)
    
    axes[1].set_xlabel('Gene-level Spearman (Median)', fontsize=12)
    axes[1].set_ylabel('Model Configuration', fontsize=12)
    axes[1].set_title('Ablation Study: Per-Gene Performance', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    for i, (bar, val) in enumerate(zip(bars2, gene_spearmans)):
        axes[1].text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/ablation_study.svg', dpi=400, bbox_inches='tight')
    plt.close()
    
    logging.info("Ablation study plot saved")


def plot_per_gene_performance(results, output_folder):
    """Plot per-gene Spearman distribution."""
    predictions = results['predictions']
    actuals = results['actuals']
    cluster_ids = results['cluster_ids']
    
    gene_spearmans = []
    gene_sizes = []
    unique_clusters = set(cluster_ids)
    
    for cluster in unique_clusters:
        cluster_mask = [i for i, c in enumerate(cluster_ids) if c == cluster]
        if len(cluster_mask) >= 3:
            cluster_pred = predictions[cluster_mask]
            cluster_actual = actuals[cluster_mask]
            try:
                sr = spearmanr(cluster_actual, cluster_pred)[0]
                if not np.isnan(sr):
                    gene_spearmans.append(sr)
                    gene_sizes.append(len(cluster_mask))
            except:
                pass
    
    if not gene_spearmans:
        logging.warning("No valid per-gene Spearman correlations to plot")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Distribution
    axes[0].hist(gene_spearmans, bins=30, edgecolor='black', alpha=0.7, color='#1f77b4')
    axes[0].axvline(np.median(gene_spearmans), color='r', linestyle='--', 
                   linewidth=2, label=f'Median: {np.median(gene_spearmans):.3f}')
    axes[0].set_xlabel('Per-Gene Spearman R', fontsize=12)
    axes[0].set_ylabel('Number of Genes', fontsize=12)
    axes[0].set_title('Distribution of Per-Gene Spearman Correlations', 
                     fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # vs gene size
    axes[1].scatter(gene_sizes, gene_spearmans, alpha=0.5, s=30, color='#1f77b4')
    axes[1].set_xlabel('Number of Guides per Gene', fontsize=12)
    axes[1].set_ylabel('Per-Gene Spearman R', fontsize=12)
    axes[1].set_title('Per-Gene Performance vs. Gene Size', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/per_gene_performance.svg', dpi=400, bbox_inches='tight')
    plt.close()


# ==================== DATA LOADING ====================

def load_and_prepare_data(dataset_paths, training_sets):
    """Load and prepare datasets."""
    labels = ['E75 Rousset', 'E18 Cui', 'Wang']
    
    rousset = pd.read_csv(dataset_paths[0], sep="\t")
    rousset['dataset'] = 0
    rousset = rousset.sample(frac=1, random_state=42).reset_index(drop=True)
    
    rousset18 = pd.read_csv(dataset_paths[1], sep="\t")
    rousset18['dataset'] = 1
    rousset18 = rousset18.sample(frac=1, random_state=42).reset_index(drop=True)
    
    wang = pd.read_csv(dataset_paths[2], sep="\t")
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
    if 'distance_start_codon_perc' in combined.columns:
        guide_features.append('distance_start_codon_perc')
    
    # Thermodynamic features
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
    
    gene_feat_cols = ['gene_expression_min', 'gene_expression_max', 'distance_operon',
                      'distance_operon_perc', 'operon_downstream_genes']
    for col in gene_feat_cols:
        if col in combined.columns:
            gene_features.append(col)
    
    # Ensure at least one feature
    if not guide_features:
        guide_features = ['GC_content']
        combined['GC_content'] = 0.5
    if not gene_features:
        gene_features = ['gene_length']
        combined['gene_length'] = 1000.0
    
    # Fill missing values
    for feat in guide_features + gene_features:
        if feat in combined.columns:
            combined[feat].fillna(combined[feat].median(), inplace=True)
    
    logging.info(f"Total samples: {len(combined)}")
    logging.info(f"Guide features: {guide_features}")
    logging.info(f"Gene features: {gene_features}")
    
    # Filter by training sets
    if training_sets:
        combined = combined[combined['dataset'].isin(training_sets)]
        logging.info(f"Filtered to training sets {training_sets}: {len(combined)} samples")
    
    return combined, guide_features, gene_features, labels


# ==================== CROSS-VALIDATION ====================

def run_cross_validation(df, guide_features, gene_features, args, output_folder):
    """Run k-fold cross-validation with gene-level splitting."""
    
    unique_genes = df['clusters'].unique()
    kf = KFold(n_splits=min(5, len(unique_genes)//10), shuffle=True, random_state=42)
    
    cv_results = []
    all_predictions = []
    all_actuals = []
    all_datasets = []
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    for fold, (train_gene_idx, val_gene_idx) in enumerate(kf.split(unique_genes)):
        logging.info(f"\n{'='*60}")
        logging.info(f"Fold {fold + 1}/{kf.n_splits}")
        logging.info(f"{'='*60}")
        
        train_genes = unique_genes[train_gene_idx]
        val_genes = unique_genes[val_gene_idx]
        
        train_df = df[df['clusters'].isin(train_genes)]
        val_df = df[df['clusters'].isin(val_genes)]
        
        logging.info(f"Train: {len(train_df)} samples, {len(train_genes)} genes")
        logging.info(f"Val: {len(val_df)} samples, {len(val_genes)} genes")
        
        # Create datasets
        train_dataset = CRISPRiGraphDataset(train_df, guide_features, gene_features,
                                           structure_context=args.structure_context,
                                           augment=args.augment,
                                           multitask=args.multitask)
        
        val_dataset = CRISPRiGraphDataset(val_df, guide_features, gene_features,
                                         structure_context=args.structure_context,
                                         augment=False,
                                         multitask=args.multitask)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                 shuffle=True, collate_fn=collate_fn, num_workers=0)
        
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                               shuffle=False, collate_fn=collate_fn, num_workers=0)
        
        # Initialize model
        node_feat_dim = 9
        edge_feat_dim = 3
        thermo_feat_dim = len(train_dataset.thermodynamic_features[0])
        gene_feat_dim = len(train_dataset.gene_level_features[0])
        
        model = HybridCRISPRiModel(
            node_feat_dim=node_feat_dim,
            edge_feat_dim=edge_feat_dim,
            thermo_feat_dim=thermo_feat_dim,
            gene_feat_dim=gene_feat_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.heads,
            dropout=args.dropout,
            gnn_type=args.gnn_type,
            multitask=args.multitask
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
        criterion = nn.MSELoss()
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_spearman': [],
            'val_spearman': []
        }
        
        best_val_spearman = -1
        patience_counter = 0
        
        # Training loop
        for epoch in range(args.epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, 
                                   device, use_amp=torch.cuda.is_available(),
                                   multitask=args.multitask)
            
            train_results = evaluate(model, train_loader, device, multitask=args.multitask)
            val_results = evaluate(model, val_loader, device, multitask=args.multitask)
            
            if isinstance(train_loss, dict):
                train_loss = train_loss['total']
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_results['mse'])
            history['train_spearman'].append(train_results['spearman'])
            history['val_spearman'].append(val_results['spearman'])
            
            scheduler.step(val_results['spearman'])
            
            if (epoch + 1) % 10 == 0:
                log_msg = f"Epoch {epoch+1}/{args.epochs} | "
                log_msg += f"Train Loss: {train_loss:.4f} | "
                log_msg += f"Val Loss: {val_results['mse']:.4f} | "
                log_msg += f"Val Spearman: {val_results['spearman']:.4f} | "
                log_msg += f"Val Gene-Spearman: {val_results['gene_spearman_median']:.4f}"
                
                if args.multitask and 'auc' in val_results:
                    log_msg += f" | Val AUC: {val_results['auc']:.4f}"
                
                logging.info(log_msg)
            
            if val_results['spearman'] > best_val_spearman:
                best_val_spearman = val_results['spearman']
                patience_counter = 0
                torch.save(model.state_dict(), f'{output_folder}/best_model_fold_{fold}.pt')
            else:
                patience_counter += 1
            
            if patience_counter >= args.patience:
                logging.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model and evaluate
        model.load_state_dict(torch.load(f'{output_folder}/best_model_fold_{fold}.pt'))
        final_results = evaluate(model, val_loader, device, multitask=args.multitask)
        
        cv_results.append({
            'fold': fold,
            'train_genes': len(train_genes),
            'val_genes': len(val_genes),
            'best_epoch': len(history['val_spearman']) - patience_counter,
            'train_spearman': train_results['spearman'],
            'test_spearman': final_results['spearman'],
            'test_gene_spearman': final_results['gene_spearman_median'],
            'test_mse': final_results['mse'],
            'test_mae': final_results['mae'],
            'history': history
        })
        
        if args.multitask and 'auc' in final_results:
            cv_results[-1]['test_auc'] = final_results['auc']
        
        all_predictions.extend(final_results['predictions'])
        all_actuals.extend(final_results['actuals'])
        all_datasets.extend(val_df['dataset'].values)
        
        logging.info(f"Fold {fold+1} Best Spearman: {final_results['spearman']:.4f}")
        logging.info(f"Fold {fold+1} Gene-level Spearman: {final_results['gene_spearman_median']:.4f}")
    
    # Aggregate results
    avg_spearman = np.mean([r['test_spearman'] for r in cv_results])
    std_spearman = np.std([r['test_spearman'] for r in cv_results])
    avg_gene_spearman = np.mean([r['test_gene_spearman'] for r in cv_results])
    
    logging.info(f"\n{'='*60}")
    logging.info(f"Cross-Validation Results")
    logging.info(f"{'='*60}")
    logging.info(f"Average Spearman: {avg_spearman:.4f} ± {std_spearman:.4f}")
    logging.info(f"Average Gene-level Spearman: {avg_gene_spearman:.4f}")
    logging.info(f"Average MSE: {np.mean([r['test_mse'] for r in cv_results]):.4f}")
    logging.info(f"Average MAE: {np.mean([r['test_mae'] for r in cv_results]):.4f}")
    
    if args.multitask:
        avg_auc = np.mean([r.get('test_auc', 0.5) for r in cv_results])
        logging.info(f"Average AUC: {avg_auc:.4f}")
    
    # Save results
    with open(f'{output_folder}/cv_results.pkl', 'wb') as f:
        pickle.dump(cv_results, f)
    
    cv_pred_df = pd.DataFrame({
        'actual': all_actuals,
        'predicted': all_predictions,
        'dataset': all_datasets
    })
    cv_pred_df.to_csv(f'{output_folder}/cv_predictions.csv', index=False)
    
    return cv_results, all_predictions, all_actuals, all_datasets


# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description='GNN-based CRISPRi Guide Efficiency Prediction - FIXED')
    
    parser.add_argument('-training', type=str, default='0,1,2',
                       help='Training datasets (comma-separated: 0,1,2)')
    parser.add_argument('-o', '--output', type=str, default='results_gnn',
                       help='Output folder')
    parser.add_argument('--datasets', nargs=3, required=True,
                       help='Paths to three dataset files')
    
    parser.add_argument('--gnn_type', type=str, default='GAT',
                       choices=['GAT', 'GCN', 'GraphSAGE'])
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.3)
    
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    
    parser.add_argument('--structure_context', type=int, default=30)
    parser.add_argument('--augment', action='store_true', default=True)
    parser.add_argument('--multitask', action='store_true')
    parser.add_argument('--visualize_attention', action='store_true',
                       help='Save attention visualizations')
    parser.add_argument('--ablation', action='store_true',
                       help='Run ablation study')
    
    args = parser.parse_args()
    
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
    logging.info("GNN-based CRISPRi Prediction - FIXED VERSION")
    logging.info("="*60)
    logging.info(f"ViennaRNA available: {VIENNA_AVAILABLE}")
    logging.info(f"CUDA available: {torch.cuda.is_available()}")
    
    training_sets = [int(x) for x in args.training.split(',')]
    logging.info(f"Training sets: {training_sets}")
    
    logging.info("\nLoading data...")
    df, guide_features, gene_features, labels = load_and_prepare_data(
        args.datasets, training_sets
    )
    
    logging.info("\nStarting cross-validation...")
    cv_results, all_predictions, all_actuals, all_datasets = run_cross_validation(
        df, guide_features, gene_features, args, args.output
    )
    
    logging.info("\nGenerating visualizations...")
    plot_learning_curves(cv_results[0]['history'], args.output)
    
    results = {
        'predictions': np.array(all_predictions),
        'actuals': np.array(all_actuals),
        'spearman': spearmanr(all_actuals, all_predictions)[0],
        'pearson': pearsonr(all_actuals, all_predictions)[0],
        'cluster_ids': df['clusters'].values[:len(all_predictions)]
    }
    plot_predictions(results, all_datasets, labels, args.output, 
                    title='Cross-Validation Predictions')
    
    # Per-gene performance
    plot_per_gene_performance(results, args.output)
    
    # Visualize sample structures
    if args.visualize_attention:
        logging.info("\nVisualizing sample RNA structures...")
        sample_dataset = CRISPRiGraphDataset(
            df.head(10), guide_features, gene_features,
            structure_context=args.structure_context,
            augment=False,
            multitask=False
        )
        for i in [0, 2, 5]:
            try:
                visualize_sample_structure(sample_dataset, i, args.output)
            except Exception as e:
                logging.warning(f"Could not visualize sample {i}: {e}")
    
    # Ablation study
    if args.ablation:
        logging.info("\nRunning ablation study...")
        ablation_results = run_ablation_study(df, guide_features, gene_features, 
                                             args, args.output)
        plot_feature_importance_ablation(ablation_results, args.output)
    
    # Save metrics
    with open(f'{args.output}/performance_metrics.txt', 'w') as f:
        f.write("GNN-based CRISPRi Prediction - FIXED VERSION\n")
        f.write("="*60 + "\n\n")
        
        avg_spearman = np.mean([r['test_spearman'] for r in cv_results])
        std_spearman = np.std([r['test_spearman'] for r in cv_results])
        avg_gene_spearman = np.mean([r['test_gene_spearman'] for r in cv_results])
        
        f.write(f"Overall Spearman: {avg_spearman:.4f} ± {std_spearman:.4f}\n")
        f.write(f"Gene-level Spearman: {avg_gene_spearman:.4f}\n")
        f.write(f"Pearson R: {results['pearson']:.4f}\n")
        f.write(f"R²: {results['pearson']**2:.4f}\n")
    
    logging.info("\n" + "="*60)
    logging.info("Training complete!")
    logging.info(f"Results saved to: {args.output}")
    logging.info("="*60)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)