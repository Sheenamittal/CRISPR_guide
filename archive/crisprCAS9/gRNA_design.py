"""
CRISPR-Cas9 Guide RNA Generator
Uses trained MERF model to generate and score gRNAs from genomic data
*** MODIFIED TO ACCEPT GENE CONTEXT FEATURES FOR ADVANCED MODELS ***
"""

import os
import sys
import argparse
import pickle
import joblib
import json
import numpy as np
import pandas as pd
import time
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO
from Bio.Seq import Seq
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

# Start timing the execution
start_time = time.time()

# --- NEW ---
# This is the list of 8 context features our new model expects, IN THIS EXACT ORDER.
# This list comes from the 'metadata.json' file for your trained model.
CONTEXT_FEATURES_ORDERED = [
    "gene_GC_content",
    "distance_operon",
    "distance_operon_perc",
    "operon_downstream_genes",
    "ess_gene_operon",
    "gene_length",
    "gene_expression_min",
    "gene_expression_max"
]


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
    
    # Our model expects 20-mer guides (80 features). Pad/truncate just in case.
    target_len = 80 # 20 positions * 4 features
    encoded_arr = np.array(encoded)
    
    if len(encoded_arr) < target_len:
        padding = np.zeros(target_len - len(encoded_arr))
        encoded_arr = np.concatenate([encoded_arr, padding])
    elif len(encoded_arr) > target_len:
        encoded_arr = encoded_arr[:target_len]
        
    return encoded_arr

# MERF Model Implementation (Unchanged)
class MERF(BaseEstimator, RegressorMixin):
    """Mixed Effects Random Forest."""
    
    def __init__(self, n_estimators=100, min_samples_leaf=2, max_features=None,
                 max_iter=10, tol=1e-4, random_state=None):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state
        )
        self.cluster_ids = None
        self.b = None
        self.Z = None
        self.sigma2 = None
        self.D = None
        
    def fit(self, X, y, groups):
        self.X = X
        self.y = y
        self.cluster_ids = np.unique(groups)
        n_clusters = len(self.cluster_ids)
        cluster_map = {c: i for i, c in enumerate(self.cluster_ids)}
        n_samples = len(y)
        self.Z = np.zeros((n_samples, n_clusters))
        for i, g in enumerate(groups):
            self.Z[i, cluster_map[g]] = 1
        self.b = np.zeros(n_clusters)
        self.sigma2 = 1.0
        self.D = np.eye(n_clusters)
        self.rf.fit(X, y)
        
        for i in range(self.max_iter):
            old_b = self.b.copy()
            self._estep()
            self._mstep()
            if np.allclose(old_b, self.b, rtol=self.tol):
                break
        return self
    
    def _estep(self):
        f = self.rf.predict(self.X)
        r = self.y - f
        ZtZ = self.Z.T @ self.Z
        n_clusters = len(self.cluster_ids)
        ridge_lambda = 1e-6
        v_inv = np.linalg.inv(ZtZ + ridge_lambda * np.eye(n_clusters))
        self.b = v_inv @ self.Z.T @ r
    
    def _mstep(self):
        y_adj = self.y - self.Z @ self.b
        self.rf.fit(self.X, y_adj)
        f = self.rf.predict(self.X)
        r = self.y - f - self.Z @ self.b
        self.sigma2 = np.mean(r ** 2)
        self.D = np.diag(np.maximum(1e-6, self.b ** 2))
    
    def predict(self, X, groups=None):
        y_pred = self.rf.predict(X)
        if groups is not None:
            Z_new = np.zeros((len(X), len(self.cluster_ids)))
            for i, g in enumerate(groups):
                if g in self.cluster_ids:
                    idx = np.where(self.cluster_ids == g)[0][0]
                    Z_new[i, idx] = 1
            y_pred += Z_new @ self.b
        return y_pred

class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

# --- MODIFIED --- Argument parser
def parse_args():
    """Parse command line arguments."""
    parser = MyParser(usage='python %(prog)s [options]',
                     formatter_class=argparse.RawTextHelpFormatter,
                     description="""
CRISPR-Cas9 Guide RNA Generator
Uses trained MERF model to generate and score gRNAs from genomic data
                     """)
    
    parser.add_argument("-f", "--fasta", required=True, 
                        help="Input FASTA file with genomic sequences")
    parser.add_argument("-g", "--gff", required=True, 
                        help="Input GFF3 file with genomic annotations")
    parser.add_argument("-m", "--model", required=True, 
                        help="Path to trained model bundle (directory or .pkl file)")
    
    # --- NEW REQUIRED ARGUMENT ---
    parser.add_argument("--gene_features", required=True, 
                        help="REQUIRED: Path to CSV/TSV file mapping gene IDs to context features.\n"
                             "Must contain a 'gene_id' column matching the GFF, and all context feature columns:\n"
                             f"{', '.join(CONTEXT_FEATURES_ORDERED)}")
    
    parser.add_argument("-o", "--output", default="grna_results", 
                        help="Output folder name (default: grna_results)")
    parser.add_argument("-l", "--length", type=int, default=20, 
                        help="Length of gRNA (default: 20). MUST match model training (e.g., 20)")
    parser.add_argument("-p", "--pam", default="NGG", 
                        help="PAM sequence to search for (default: NGG)")
    parser.add_argument("-n", "--num", type=int, default=3, 
                        help="Number of top gRNAs to output per gene (default: 3)")
    parser.add_argument("--min-score", type=float, default=0.4, 
                        help="Minimum efficiency score to include gRNA (default: 0.4)")
    parser.add_argument("--max-gc", type=float, default=85, 
                        help="Maximum GC content percentage (default: 85)")
    parser.add_argument("--min-gc", type=float, default=30, 
                        help="Minimum GC content percentage (default: 30)")
    parser.add_argument("--scaler", 
                        help="Path to fitted StandardScaler pickle file (DEPRECATED if using a pipeline bundle)")
    parser.add_argument("--target-genes", 
                        help="Comma-separated list of target gene IDs (optional)")
    parser.add_argument("--shap", choices=["yes", "no"], default="no",
                        help="Whether to generate SHAP plots (default: no)")
    
    return parser.parse_args()

def setup_output_directory(output_dir):
    """Set up the output directory, handle overwrite if needed."""
    try:
        os.makedirs(output_dir, exist_ok=False)
    except FileExistsError:
        overwrite = input(f"Directory {output_dir} already exists. Overwrite? (y/n): ")
        if overwrite.lower() == "y":
            import shutil
            shutil.rmtree(output_dir)
            os.makedirs(output_dir)
        elif overwrite.lower() == "n":
            new_name = input("Please enter a new output directory name: ")
            os.makedirs(new_name, exist_ok=True)
            return new_name
        else:
            print("Invalid choice. Exiting.")
            sys.exit(1)
    return output_dir

def parse_gff(gff_file, biotypes=None):
    """Parse GFF3 file and extract gene information."""
    print(f"Parsing GFF file: {gff_file}")
    genes = []
    
    if biotypes is None:
        biotypes = ["gene", "CDS", "mRNA"]
    
    try:
        with open(gff_file, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                
                parts = line.strip().split('\t')
                if len(parts) < 9:
                    continue
                
                feature_type = parts[2].lower()
                if feature_type in biotypes or feature_type in ["gene", "cds", "mrna"]:
                    seqid = parts[0]
                    start = int(parts[3])
                    end = int(parts[4])
                    strand = parts[6]
                    
                    # Parse attributes
                    attrs = {}
                    for attr in parts[8].split(';'):
                        if '=' in attr:
                            key, value = attr.split('=', 1)
                            attrs[key] = value
                    
                    # Prioritize 'gene_id' if it exists, matching MERF_crispri.py logic
                    gene_id = attrs.get('gene_id', attrs.get('ID', f"{seqid}_{start}_{end}"))
                    gene_name = attrs.get('Name', attrs.get('gene_name', gene_id))
                    
                    genes.append({
                        'seqid': seqid,
                        'feature': feature_type,
                        'start': start,
                        'end': end,
                        'strand': strand,
                        'id': gene_id,
                        'name': gene_name,
                        'length': end - start + 1
                    })
                    
        print(f"Found {len(genes)} gene features")
        return genes
        
    except Exception as e:
        print(f"Error parsing GFF file: {str(e)}")
        sys.exit(1)

def load_genome(fasta_file):
    """Load genome sequences from FASTA file."""
    print(f"Loading genome from FASTA file: {fasta_file}")
    genome = {}
    try:
        for record in SeqIO.parse(fasta_file, "fasta"):
            # Use the robust parsing logic needed for this specific FASTA file
            # This handles complex headers like >gi|...|ref|NC_000913.3|
            clean_id = record.id
            if 'NC_000913.3' in clean_id:
                clean_id = 'NC_000913.3'
            else:
                # Fallback to the simple split
                clean_id = record.id.split()[0] 

            genome[clean_id] = str(record.seq).upper()
        
        if 'NC_000913.3' not in genome:
             print("Warning: The FASTA parser failed to find the primary contig 'NC_000913.3'.")
             print(f"Found IDs (first 5): {list(genome.keys())[:5]}...")
        
        print(f"Loaded {len(genome)} sequences from FASTA file")
        return genome
    except Exception as e:
        print(f"Error loading genome: {str(e)}")
        sys.exit(1)

def find_pam_sites(sequence, pam_pattern="NGG", grna_length=20):
    """Find all PAM sites in a sequence."""
    pam_sites = []
    seq_len = len(sequence)
    
    def match_pattern(seq, pattern, start_pos):
        for i, p in enumerate(pattern):
            if p != 'N' and seq[start_pos + i] != p:
                return False
        return True
    
    # Search for PAM on forward strand
    for i in range(seq_len - len(pam_pattern) - grna_length + 1):
        if match_pattern(sequence, pam_pattern, i + grna_length):
            pam_site = {
                'start': i,
                'end': i + grna_length,
                'strand': '+',
                'sequence': sequence[i:i+grna_length],
                'pam': sequence[i+grna_length:i+grna_length+len(pam_pattern)]
            }
            pam_sites.append(pam_site)
    
    # Search for PAM on reverse strand
    rev_pam = str(Seq(pam_pattern).reverse_complement())
    for i in range(seq_len - len(rev_pam) - grna_length + 1):
        if match_pattern(sequence, rev_pam, i):
            pam_site = {
                'start': i + len(rev_pam),
                'end': i + len(rev_pam) + grna_length,
                'strand': '-',
                'sequence': str(Seq(sequence[i+len(rev_pam):i+len(rev_pam)+grna_length]).reverse_complement()),
                'pam': str(Seq(sequence[i:i+len(rev_pam)]).reverse_complement())
            }
            pam_sites.append(pam_site)
    
    return pam_sites

# --- MODIFIED --- generate_grnas (now accepts gene_features_map)
def generate_grnas(genome, genes, gene_features_map, args):
    """Generate gRNAs for each gene and attach context features."""
    print(f"Generating gRNAs from genome sequences")
    all_grnas = []
    
    target_genes = None
    if args.target_genes:
        target_genes = args.target_genes.split(',')
        print(f"Targeting specific genes: {target_genes}")
    
    # Create a default Series for genes not found in the feature map
    # This will have 0s for all expected features.
    missing_feature_data = pd.Series(data=[0.0]*len(CONTEXT_FEATURES_ORDERED), index=CONTEXT_FEATURES_ORDERED)
    # gene_length is special, it's not in this list, it comes from the GFF.

    try:
        for gene in genes:
            if target_genes and (gene['id'] not in target_genes and gene['name'] not in target_genes):
                continue
                
            if gene['seqid'] not in genome:
                print(f"Warning: Sequence {gene['seqid']} not found in FASTA, skipping gene {gene['id']}")
                continue
            
            seq = genome[gene['seqid']]
            start_pos = max(0, gene['start'] - 1 - 20) 
            end_pos = min(len(seq), gene['end'] + 20)
            gene_seq = seq[start_pos:end_pos]
            
            pam_sites = find_pam_sites(gene_seq, args.pam, args.length)
            
            # --- NEW: Look up this gene's context features ---
            try:
                gene_data = gene_features_map.loc[gene['id']]
            except KeyError:
                gene_data = missing_feature_data # Use the all-zero Series
            
            for site in pam_sites:
                gc_content = (site['sequence'].count('G') + site['sequence'].count('C')) / len(site['sequence']) * 100
                
                if gc_content < args.min_gc or gc_content > args.max_gc:
                    continue
                
                grna_start = start_pos + site['start'] + 1
                grna_end = start_pos + site['end']
                
                grna = {
                    'gene_id': gene['id'],
                    'gene_name': gene['name'],
                    'gene_start': gene['start'],
                    'gene_end': gene['end'],
                    'gene_strand': gene['strand'],
                    'grna_start': grna_start,
                    'grna_end': grna_end,
                    'grna_strand': site['strand'],
                    'sequence': site['sequence'],
                    'pam': site['pam'],
                    'full_seq': site['sequence'] + site['pam'],
                    'gc_content': gc_content,
                    'gene_pos': grna_start - gene['start'] if gene['strand'] == '+' else gene['end'] - grna_end,
                    'gene_pos_percent': (grna_start - gene['start']) / gene['length'] * 100 if gene['strand'] == '+' 
                                    else (gene['end'] - grna_end) / gene['length'] * 100,
                    
                    # --- NEW: Add all context features to the gRNA dictionary ---
                    # Add gene_length (from GFF) and then the rest from the map
                    'gene_length': gene['length'],
                    'gene_GC_content': gene_data.get('gene_GC_content', 0),
                    'distance_operon': gene_data.get('distance_operon', 0),
                    'distance_operon_perc': gene_data.get('distance_operon_perc', 0),
                    'operon_downstream_genes': gene_data.get('operon_downstream_genes', 0),
                    'ess_gene_operon': gene_data.get('ess_gene_operon', 0),
                    'gene_expression_min': gene_data.get('gene_expression_min', 0),
                    'gene_expression_max': gene_data.get('gene_expression_max', 0)
                }
                all_grnas.append(grna)
            
            if pam_sites:
                 print(f"Generated {len(pam_sites)} potential gRNAs for gene {gene['id']}")
        
        print(f"Total gRNAs generated: {len(all_grnas)}")
        return all_grnas
        
    except Exception as e:
        print(f"Error generating gRNAs: {str(e)}")
        import traceback
        print(traceback.format_exc())
        sys.exit(1)

# --- MODIFIED --- load_model_bundle (added 'estimator_pipeline.joblib')
def load_model_bundle(model_path):
    """Load a model bundle directory or single model file."""
    bundle = {"model": None, "scaler": None, "headers": None, "meta": None}
    if os.path.isdir(model_path):
        # --- ADDED 'estimator_pipeline.joblib' TO THE FRONT ---
        candidates = ["estimator_pipeline.joblib", "estimator.joblib", "model.joblib", "estimator.pkl", "model.pkl", "merf_fold4.pkl"]
        model_found = False
        for fn in candidates:
            p = os.path.join(model_path, fn)
            if os.path.exists(p):
                try:
                    bundle["model"] = joblib.load(p)
                    model_found = True
                    break
                except Exception:
                    try:
                        with open(p, "rb") as fh:
                            bundle["model"] = pickle.load(fh)
                        model_found = True
                        break
                    except Exception:
                        continue
        
        if not model_found:
            return bundle # Return bundle with model=None

        # optional scaler (ONLY if not a pipeline)
        if not isinstance(bundle["model"], Pipeline):
             scaler_path = os.path.join(model_path, "scaler.joblib")
             if os.path.exists(scaler_path):
                 bundle["scaler"] = joblib.load(scaler_path)

        headers_path = os.path.join(model_path, "headers.json")
        if os.path.exists(headers_path):
            with open(headers_path) as fh:
                bundle["headers"] = json.load(fh)
        meta_path = os.path.join(model_path, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                bundle["meta"] = json.load(fh)
        return bundle
    else:
        # single file: try joblib then pickle
        try:
            bundle["model"] = joblib.load(model_path)
            return bundle
        except Exception:
            try:
                with open(model_path, "rb") as fh:
                    bundle["model"] = pickle.load(fh)
                return bundle
            except Exception as e:
                raise FileNotFoundError(f"Could not load model from {model_path}: {e}")

# --- MODIFIED --- predict_efficiency (builds the 88-feature vector)
def predict_efficiency(grnas, model_path, scaler_path=None):
    """Predict efficiency scores using the trained model or model bundle."""
    print(f"Predicting efficiency scores using model: {model_path}")
    
    if not grnas:
        print("No gRNAs were generated for prediction.")
        return []
    
    try:
        # Load model or bundle
        bundle = load_model_bundle(model_path)
        model = bundle.get("model")
        
        if model is None:
            raise ValueError(f"No model found at {model_path}. Looked for {candidates} etc.")
        
        print(f"Model loaded successfully. Type: {type(model)}")

        # --- NEW FEATURE PREPARATION LOGIC ---
        X = []
        for grna in grnas:
            # 1. Get sequence features (80 features)
            seq_features = encode_sequence(grna['sequence']) 
            
            # 2. Get context features IN THE CORRECT ORDER
            context_vals = [grna[key] for key in CONTEXT_FEATURES_ORDERED]
            context_features = np.array(context_vals, dtype=np.float64)

            # 3. Concatenate (80 + 8 = 88 features)
            all_features = np.concatenate([seq_features, context_features])
            X.append(all_features)
        
        X = np.array(X)
        
        if X.size == 0:
            print("Warning: No features extracted from gRNAs.")
            return grnas
        
        print(f"Feature matrix created for prediction. Shape: {X.shape}")
        
        # --- PREDICTION LOGIC ---
        # If model is a Pipeline, it handles scaling internally.
        # If not, use the old logic.
        from sklearn.pipeline import Pipeline
        if isinstance(model, Pipeline):
            print("Model is a Pipeline. Calling model.predict()...")
            model_input = X # Pipeline expects raw, unscaled data
        else:
            print("Model is not a Pipeline. Applying external scaler...")
            bundle_scaler = bundle.get("scaler")
            if bundle_scaler is not None:
                model_input = bundle_scaler.transform(X)
            elif scaler_path and os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                model_input = scaler.transform(X)
            else:
                print("Warning: No scaler found for non-pipeline model. Fitting new scaler.")
                scaler = StandardScaler()
                model_input = scaler.fit_transform(X)
        
        # Predict
        if isinstance(model, MERF) or (isinstance(model, Pipeline) and isinstance(model.named_steps.get('model'), MERF)):
            # MERF requires groups; create dummy groups for prediction
            dummy_groups = np.array(['prediction'] * len(model_input))
            
            # If it's a pipeline, we must pass 'groups' to the model step
            if isinstance(model, Pipeline):
                print("Predicting with MERF pipeline (passing model__groups)...")
                y_pred = model.predict(model_input, groups=dummy_groups)
            else:
                print("Predicting with standalone MERF model...")
                y_pred = model.predict(model_input, groups=dummy_groups)
        else:
            print("Predicting with standard model...")
            y_pred = model.predict(model_input)
        
        # Add predictions to gRNAs
        for i, grna in enumerate(grnas):
            grna['efficiency_score'] = float(y_pred[i])
        
        print(f"Efficiency prediction complete for {len(grnas)} gRNAs")
        return grnas
        
    except Exception as e:
        print(f"Error predicting efficiency: {str(e)}")
        import traceback
        print(traceback.format_exc())
        sys.exit(1)

# --- UNCHANGED FUNCTIONS BELOW ---

def filter_grnas(grnas, args):
    """Filter gRNAs based on efficiency score and select top N per gene."""
    print(f"Filtering gRNAs with minimum score: {args.min_score}")
    
    filtered_grnas = [g for g in grnas if 'efficiency_score' in g and g['efficiency_score'] >= args.min_score]
    print(f"After filtering: {len(filtered_grnas)} of {len(grnas)} gRNAs remain")
    
    gene_grnas = {}
    for grna in filtered_grnas:
        gene_id = grna['gene_id']
        if gene_id not in gene_grnas:
            gene_grnas[gene_id] = []
        gene_grnas[gene_id].append(grna)
    
    selected_grnas = []
    for gene_id, gene_grnas_list in gene_grnas.items():
        sorted_grnas = sorted(gene_grnas_list, key=lambda x: x['efficiency_score'], reverse=True)
        selected_grnas.extend(sorted_grnas[:args.num])
    
    print(f"Selected {len(selected_grnas)} top gRNAs across {len(gene_grnas)} genes")
    return selected_grnas

def generate_shap_plots(model, grnas, output_dir):
    """Generate SHAP plots for model interpretation."""
    print("Generating SHAP plots for model interpretation")
    
    try:
        import shap
        
        shap_dir = os.path.join(output_dir, "shap_plots")
        os.makedirs(shap_dir, exist_ok=True)
        
        # Prepare feature matrix - REBUILDING THE 88-FEATURE VECTOR
        features = []
        for grna in grnas[:3000]:  # Limit to 3000
            seq_features = encode_sequence(grna['sequence'])
            context_vals = [grna[key] for key in CONTEXT_FEATURES_ORDERED]
            context_features = np.array(context_vals, dtype=np.float64)
            all_features = np.concatenate([seq_features, context_features])
            features.append(all_features)
        
        X = np.array(features)

        # Handle pipeline for SHAP
        if isinstance(model, Pipeline):
            # SHAP works better on the model itself, after scaling
            scaler = model.named_steps['scaler']
            model_to_explain = model.named_steps['model']
            X_scaled = scaler.transform(X)
            print("Creating SHAP TreeExplainer for model step in pipeline...")
        else:
            model_to_explain = model
            X_scaled = X # Assume already scaled if not pipeline? Risky.
            print("Warning: SHAP plotting on non-pipeline model assumes data is scaled.")
        
        # Use TreeExplainer for Random Forest (inside MERF)
        if hasattr(model_to_explain, 'rf'):
             explainer = shap.TreeExplainer(model_to_explain.rf)
             shap_values = explainer.shap_values(X_scaled)
        else:
             print("SHAP explainer not compatible with this model type.")
             return

        # Generate feature names
        first_seq_len = 20 # Assuming 20-mer
        seq_headers = [f"seq_pos{i+1}_{nuc}" for i in range(first_seq_len) for nuc in ['A','C','G','T']]
        all_headers = seq_headers + CONTEXT_FEATURES_ORDERED
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_scaled, feature_names=all_headers, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_dir, "shap_summary.png"), dpi=300)
        plt.close()
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_scaled, feature_names=all_headers, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_dir, "shap_bar.png"), dpi=300)
        plt.close()
        
        print(f"SHAP plots saved to {shap_dir}")
        
    except ImportError:
        print("Warning: shap package not found. SHAP plots will not be generated.")
    except Exception as e:
        print(f"Error generating SHAP plots: {str(e)}")

def output_results(grnas, args, output_dir):
    """Output results to files."""
    print(f"Saving results to {output_dir}")
    
    df = pd.DataFrame(grnas)
    
    csv_file = os.path.join(output_dir, "grna_predictions.csv")
    df.to_csv(csv_file, index=False)
    print(f"Results saved to {csv_file}")
    
    fasta_file = os.path.join(output_dir, "grna_sequences.fasta")
    with open(fasta_file, 'w') as f:
        for i, grna in enumerate(grnas):
            header = f">gRNA_{i+1}|{grna['gene_name']}|{grna['gene_id']}|pos_{grna['grna_start']}-{grna['grna_end']}|{grna['grna_strand']}|score_{grna['efficiency_score']:.3f}"
            f.write(f"{header}\n{grna['sequence']}\n")
    print(f"FASTA sequences saved to {fasta_file}")
    
    report_file = os.path.join(output_dir, "grna_report.txt")
    with open(report_file, 'w') as f:
        # (Report writing unchanged)
        f.write("# CRISPR-Cas9 Guide RNA Report\n")
        f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Input FASTA: {args.fasta}\n")
        f.write(f"Input GFF: {args.gff}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Total gRNAs selected: {len(grnas)}\n\n")
        
    print(f"Detailed report saved to {report_file}")
    visualize_results(df, output_dir)

def visualize_results(df, output_dir):
    """Generate visualizations of the results."""
    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x='efficiency_score', bins=20)
        plt.title("Distribution of gRNA Efficiency Scores")
        plt.xlabel("Efficiency Score")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "efficiency_distribution.png"))
        plt.close()
        
        plt.figure(figsize=(10, 6))
        plt.scatter(df['gene_pos_percent'], df['efficiency_score'], alpha=0.5)
        plt.title("gRNA Efficiency vs. Position in Gene")
        plt.xlabel("Position in Gene (%)")
        plt.ylabel("Efficiency Score")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "position_vs_efficiency.png"))
        plt.close()
        
        plt.figure(figsize=(10, 6))
        plt.scatter(df['gc_content'], df['efficiency_score'], alpha=0.5)
        plt.title("gRNA Efficiency vs. GC Content")
        plt.xlabel("GC Content (%)")
        plt.ylabel("Efficiency Score")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "gc_vs_efficiency.png"))
        plt.close()
        
        print(f"Visualizations saved to {output_dir}")
    except Exception as e:
        print(f"Warning: Failed to create some visualizations: {str(e)}")

# --- MODIFIED --- main() function
def main():
    """Main function to execute the gRNA design pipeline."""
    args = parse_args()
    
    print("CRISPR-Cas9 Guide RNA Generator")
    print("==============================")
    
    output_dir = setup_output_directory(args.output)
    logging_file = os.path.join(output_dir, 'log.txt')
    logging.basicConfig(filename=logging_file, format='%(asctime)s - %(message)s', level=logging.INFO)
    log = logging.getLogger().info
    log("Started gRNA design pipeline")
    log(f"Arguments: {args}")
    
    if not os.path.exists(args.model):
        print(f"Error: Model file/dir {args.model} not found")
        sys.exit(1)
        
    # --- NEW: Load gene context features map ---
    log(f"Loading gene context features from: {args.gene_features}")
    try:
        # Try to guess separator (CSV or TSV)
        sep = '\t' if args.gene_features.endswith('.tsv') else ','
        # Load the map AND set the first column (our 'geneid' column) as the index
        gene_features_map = pd.read_csv(args.gene_features, sep=sep, index_col=0)

    # Verify all required context columns are present
            
        # Verify all required context columns are present
        missing_cols = [col for col in CONTEXT_FEATURES_ORDERED if col not in gene_features_map.columns and col != 'gene_length']
        if missing_cols:
            print(f"Error: Your gene features file is missing required columns: {missing_cols}")
            sys.exit(1)
        
        log(f"Successfully loaded features for {len(gene_features_map)} genes.")
            
    except Exception as e:
        print(f"Error loading gene features file: {str(e)}")
        sys.exit(1)

    genome = load_genome(args.fasta)
    genes = parse_gff(args.gff)
    
    # Pass the loaded feature map to the generator
    all_grnas = generate_grnas(genome, genes, gene_features_map, args)
    
    if not all_grnas:
        print("No gRNAs were generated. Check your input files or parameters.")
        sys.exit(1)
    
    scored_grnas = predict_efficiency(all_grnas, args.model, args.scaler)
    selected_grnas = filter_grnas(scored_grnas, args)
    output_results(selected_grnas, args, output_dir)
    
    if args.shap == "yes":
        try:
            bundle = load_model_bundle(args.model)
            if bundle["model"] is not None:
                generate_shap_plots(bundle["model"], selected_grnas, output_dir)
            else:
                print("SHAP analysis skipped: Could not load model.")
        except Exception as e:
            print(f"Error during SHAP analysis: {str(e)}")
    
    end_time = time.time()
    execution_time = end_time - start_time
    log(f"Pipeline completed in {execution_time:.2f} seconds")
    print(f"Pipeline execution completed in {execution_time:.2f} seconds")
    print(f"Results saved in {output_dir}")

if __name__ == "__main__":
    main()