"""
CRISPR-Cas9 Guide RNA Generator
Uses trained MERF model to generate and score gRNAs from genomic data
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

# Start timing the execution
start_time = time.time()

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

# MERF Model Implementation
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
        """Fit the MERF model."""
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
        self.D = np.diag(np.maximum(1e-6, self.b ** 2))
    
    def predict(self, X, groups=None):
        """Predict using the MERF model."""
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

class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

def parse_args():
    """Parse command line arguments."""
    parser = MyParser(usage='python %(prog)s [options]',
                     formatter_class=argparse.RawTextHelpFormatter,
                     description="""
CRISPR-Cas9 Guide RNA Generator
Uses trained MERF model to generate and score gRNAs from genomic data

Example: python gRNA_design.py -f genome.fasta -g annotations.gff3 -m model.pkl -o results

This script designs gRNAs for CRISPR-Cas9 applications and predicts their efficiency using a trained MERF model.
It can process entire genomes or specific genes within a genome.
                     """)
    
    parser.add_argument("-f", "--fasta", required=True, 
                        help="Input FASTA file with genomic sequences")
    parser.add_argument("-g", "--gff", required=True, 
                        help="Input GFF3 file with genomic annotations")
    parser.add_argument("-m", "--model", required=True, 
                        help="Path to trained model pickle file")
    parser.add_argument("-o", "--output", default="grna_results", 
                        help="Output folder name (default: grna_results)")
    parser.add_argument("-l", "--length", type=int, default=20, 
                        help="Length of gRNA (default: 20)")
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
                        help="Path to fitted StandardScaler pickle file (optional)")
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
                    
                    gene_id = attrs.get('ID', attrs.get('gene_id', f"{seqid}_{start}_{end}"))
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
            # Clean the sequence ID (remove after first space if present)
            clean_id = record.id
            if 'NC_000913.3' in clean_id:
                clean_id = 'NC_000913.3'

            genome[clean_id] = str(record.seq).upper()
        
        print(f"Loaded {len(genome)} sequences from FASTA file")
        return genome
    except Exception as e:
        print(f"Error loading genome: {str(e)}")
        sys.exit(1)

def find_pam_sites(sequence, pam_pattern="NGG", grna_length=20):
    """Find all PAM sites in a sequence."""
    pam_sites = []
    seq_len = len(sequence)
    
    # Convert ambiguous nucleotides in PAM to regex-like pattern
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
                'pam_start': i + grna_length,
                'pam_end': i + grna_length + len(pam_pattern),
                'strand': '+',
                'sequence': sequence[i:i+grna_length],
                'pam': sequence[i+grna_length:i+grna_length+len(pam_pattern)]
            }
            pam_sites.append(pam_site)
    
    # Search for PAM on reverse strand
    # For reverse strand, we look for reverse complement of PAM
    rev_pam = str(Seq(pam_pattern).reverse_complement())
    for i in range(seq_len - len(rev_pam) - grna_length + 1):
        if match_pattern(sequence, rev_pam, i):
            # The gRNA on reverse strand starts after the PAM
            pam_site = {
                'start': i + len(rev_pam),
                'end': i + len(rev_pam) + grna_length,
                'pam_start': i,
                'pam_end': i + len(rev_pam),
                'strand': '-',
                'sequence': str(Seq(sequence[i+len(rev_pam):i+len(rev_pam)+grna_length]).reverse_complement()),
                'pam': str(Seq(sequence[i:i+len(rev_pam)]).reverse_complement())
            }
            pam_sites.append(pam_site)
    
    return pam_sites

def generate_grnas(genome, genes, args):
    """Generate gRNAs for each gene."""
    print(f"Generating gRNAs from genome sequences")
    grnas_by_gene = {}
    all_grnas = []
    
    target_genes = None
    if args.target_genes:
        target_genes = args.target_genes.split(',')
        print(f"Targeting specific genes: {target_genes}")
    
    try:
        # Process each gene
        for gene in genes:
            # Skip if not in target genes (when specified)
            if target_genes and (gene['id'] not in target_genes and gene['name'] not in target_genes):
                continue
                
            if gene['seqid'] not in genome:
                print(f"Warning: Sequence {gene['seqid']} not found in FASTA file, skipping gene {gene['id']}")
                continue
            
            seq = genome[gene['seqid']]
            
            # Get gene sequence with flanking regions for better context (add 20bp on each side when possible)
            start_pos = max(0, gene['start'] - 1 - 20)  # GFF is 1-based, Python is 0-based
            end_pos = min(len(seq), gene['end'] + 20)
            gene_seq = seq[start_pos:end_pos]
            
            # Find PAM sites
            pam_sites = find_pam_sites(gene_seq, args.pam, args.length)
            gene_grnas = []
            
            # Add gene information to each gRNA
            for site in pam_sites:
                # Calculate GC content
                gc_content = (site['sequence'].count('G') + site['sequence'].count('C')) / len(site['sequence']) * 100
                
                # Skip if GC content is outside limits
                if gc_content < args.min_gc or gc_content > args.max_gc:
                    continue
                
                # Adjust genomic coordinates
                grna_start = start_pos + site['start'] + 1  # Convert to 1-based
                grna_end = start_pos + site['end']
                
                grna = {
                    'gene_id': gene['id'],
                    'gene_name': gene['name'],
                    'gene_start': gene['start'],
                    'gene_end': gene['end'],
                    'gene_strand': gene['strand'],
                    'gene_length': gene['length'],
                    'grna_start': grna_start,
                    'grna_end': grna_end,
                    'grna_strand': site['strand'],
                    'sequence': site['sequence'],
                    'pam': site['pam'],
                    'full_seq': site['sequence'] + site['pam'],
                    'gc_content': gc_content,
                    # Calculate position within gene
                    'gene_pos': grna_start - gene['start'] if gene['strand'] == '+' else gene['end'] - grna_end,
                    'gene_pos_percent': (grna_start - gene['start']) / gene['length'] * 100 if gene['strand'] == '+' 
                                    else (gene['end'] - grna_end) / gene['length'] * 100
                }
                gene_grnas.append(grna)
            
            if gene_grnas:
                grnas_by_gene[gene['id']] = gene_grnas
                all_grnas.extend(gene_grnas)
                print(f"Generated {len(gene_grnas)} potential gRNAs for gene {gene['id']} ({gene['name']})")
        
        print(f"Total gRNAs generated: {len(all_grnas)}")
        return grnas_by_gene, all_grnas
        
    except Exception as e:
        print(f"Error generating gRNAs: {str(e)}")
        import traceback
        print(traceback.format_exc())
        sys.exit(1)

def load_model_bundle(model_path):
    """Load a model bundle directory or single model file.
    If model_path is a directory, look for estimator.joblib / scaler.joblib / headers.json / metadata.json.
    If model_path is a file, fall back to pickle.load.
    Returns dict with keys: model, scaler (or None), headers (or None), meta (or None).
    """
    bundle = {"model": None, "scaler": None, "headers": None, "meta": None}
    if os.path.isdir(model_path):
        # try common filenames
        candidates = ["estimator.joblib", "model.joblib", "estimator.pkl", "model.pkl", "merf_fold4.pkl"]
        for fn in candidates:
            p = os.path.join(model_path, fn)
            if os.path.exists(p):
                try:
                    bundle["model"] = joblib.load(p)
                    break
                except Exception:
                    try:
                        with open(p, "rb") as fh:
                            bundle["model"] = pickle.load(fh)
                        break
                    except Exception:
                        continue
        # optional scaler
        scaler_path = os.path.join(model_path, "scaler.joblib")
        if os.path.exists(scaler_path):
            bundle["scaler"] = joblib.load(scaler_path)
        # headers / metadata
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


def predict_efficiency(grnas, model_path, scaler_path=None):
    """Predict efficiency scores for gRNAs using the trained model or model bundle."""
    print(f"Predicting efficiency scores using model: {model_path}")
    
    if not grnas:
        print("No gRNAs were generated for prediction.")
        return []
    
    try:
        # Load model or bundle
        bundle = load_model_bundle(model_path)
        model = bundle.get("model")
        bundle_scaler = bundle.get("scaler")
        headers = bundle.get("headers")
        
        if model is None:
            raise ValueError(f"No model found at {model_path}")
        
        # Prepare features from gRNA sequences
        X = []
        for grna in grnas:
            features = encode_sequence(grna['sequence'])
            X.append(features)
        X = np.array(X)
        
        if X.size == 0:
            print("Warning: No features extracted from gRNAs.")
            return grnas
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Determine scaler to use: bundle scaler > explicit scaler_path > fit new StandardScaler
        if bundle_scaler is not None:
            X_scaled = bundle_scaler.transform(X)
        elif scaler_path and os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            X_scaled = scaler.transform(X)
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        
        # If model is a sklearn Pipeline, assume it handles scaling internally
        model_input = X_scaled
        try:
            # if model expects raw encoded features and bundle included headers, ensure dimension matches
            if hasattr(model, "predict"):
                pass
        except Exception:
            pass
        
        # MERF requires groups; detect by isinstance or attribute presence
        if isinstance(model, MERF):
            dummy_groups = np.array(['prediction'] * len(X_scaled))
            y_pred = model.predict(model_input, groups=dummy_groups)
        else:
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

def filter_grnas(grnas, args):
    """Filter gRNAs based on efficiency score and select top N per gene."""
    print(f"Filtering gRNAs with minimum score: {args.min_score}")
    
    # Filter by minimum score
    filtered_grnas = [g for g in grnas if g['efficiency_score'] >= args.min_score]
    print(f"After filtering: {len(filtered_grnas)} of {len(grnas)} gRNAs remain")
    
    # Group by gene and select top N per gene
    gene_grnas = {}
    for grna in filtered_grnas:
        gene_id = grna['gene_id']
        if gene_id not in gene_grnas:
            gene_grnas[gene_id] = []
        gene_grnas[gene_id].append(grna)
    
    # Sort by efficiency score and select top N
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
        
        # Create directory for SHAP plots
        shap_dir = os.path.join(output_dir, "shap_plots")
        os.makedirs(shap_dir, exist_ok=True)
        
        # Prepare feature matrix
        features = []
        for grna in grnas[:3000]:  # Limit to 3000 for computational efficiency
            features.append(encode_sequence(grna['sequence']))
        
        X = np.array(features)
        
        # Create explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        
        # Create summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(shap_dir, "shap_summary.png"), dpi=300)
        plt.close()
        
        # Create bar plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, plot_type="bar", show=False)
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
    
    # Convert to DataFrame
    df = pd.DataFrame(grnas)
    
    # Save to CSV
    csv_file = os.path.join(output_dir, "grna_predictions.csv")
    df.to_csv(csv_file, index=False)
    print(f"Results saved to {csv_file}")
    
    # Save to FASTA format
    fasta_file = os.path.join(output_dir, "grna_sequences.fasta")
    with open(fasta_file, 'w') as f:
        for i, grna in enumerate(grnas):
            header = f">gRNA_{i+1}|{grna['gene_name']}|{grna['gene_id']}|pos_{grna['grna_start']}-{grna['grna_end']}|{grna['grna_strand']}|score_{grna['efficiency_score']:.3f}"
            f.write(f"{header}\n{grna['sequence']}\n")
    print(f"FASTA sequences saved to {fasta_file}")
    
    # Save detailed report
    report_file = os.path.join(output_dir, "grna_report.txt")
    with open(report_file, 'w') as f:
        f.write("# CRISPR-Cas9 Guide RNA Report\n\n")
        f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Input FASTA: {args.fasta}\n")
        f.write(f"Input GFF: {args.gff}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"gRNA length: {args.length}\n")
        f.write(f"PAM sequence: {args.pam}\n")
        f.write(f"GC content range: {args.min_gc}% - {args.max_gc}%\n")
        f.write(f"Total gRNAs selected: {len(grnas)}\n\n")
        
        f.write("## Guide RNA Details\n\n")
        for i, grna in enumerate(grnas):
            f.write(f"### gRNA {i+1}\n")
            f.write(f"Gene: {grna['gene_name']} ({grna['gene_id']})\n")
            f.write(f"Position: {grna['grna_start']}-{grna['grna_end']} ({grna['grna_strand']})\n")
            f.write(f"Sequence: {grna['sequence']}\n")
            f.write(f"PAM: {grna['pam']}\n")
            f.write(f"GC Content: {grna['gc_content']:.1f}%\n")
            f.write(f"Efficiency Score: {grna['efficiency_score']:.3f}\n\n")
    
    print(f"Detailed report saved to {report_file}")
    
    # Generate visualizations
    visualize_results(df, output_dir)

def visualize_results(df, output_dir):
    """Generate visualizations of the results."""
    try:
        # Create efficiency score distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x='efficiency_score', bins=20)
        plt.title("Distribution of gRNA Efficiency Scores")
        plt.xlabel("Efficiency Score")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "efficiency_distribution.png"))
        plt.close()
        
        # Gene-wise plot
        plt.figure(figsize=(12, 8))
        gene_avg = df.groupby('gene_name')['efficiency_score'].mean().sort_values(ascending=False)
        num_genes = min(20, len(gene_avg))
        top_genes = gene_avg.head(num_genes)
        
        sns.barplot(x=top_genes.index, y=top_genes.values)
        plt.title(f"Average gRNA Efficiency by Gene (Top {num_genes})")
        plt.xlabel("Gene")
        plt.ylabel("Average Efficiency Score")
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "gene_efficiency.png"))
        plt.close()
        
        # Position vs efficiency plot
        plt.figure(figsize=(10, 6))
        plt.scatter(df['gene_pos_percent'], df['efficiency_score'], alpha=0.5)
        plt.title("gRNA Efficiency vs. Position in Gene")
        plt.xlabel("Position in Gene (%)")
        plt.ylabel("Efficiency Score")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "position_vs_efficiency.png"))
        plt.close()
        
        # GC content vs efficiency plot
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

def main():
    """Main function to execute the gRNA design pipeline."""
    # Parse command line arguments
    args = parse_args()
    
    print("CRISPR-Cas9 Guide RNA Generator")
    print("==============================")
    
    # Set up logging
    output_dir = setup_output_directory(args.output)
    logging_file = os.path.join(output_dir, 'log.txt')
    logging.basicConfig(filename=logging_file, format='%(asctime)s - %(message)s', level=logging.INFO)
    logging.info("Started gRNA design pipeline")
    logging.info(f"Arguments: {args}")
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found")
        sys.exit(1)
    
    # Load genome sequences
    genome = load_genome(args.fasta)
    
    # Parse GFF file
    genes = parse_gff(args.gff)
    
    # Generate gRNAs
    grnas_by_gene, all_grnas = generate_grnas(genome, genes, args)
    
    if not all_grnas:
        print("No gRNAs were generated. Check your input files or parameters.")
        sys.exit(1)
    
    # Predict efficiency scores
    scored_grnas = predict_efficiency(all_grnas, args.model, args.scaler)
    
    # Filter gRNAs and select top ones
    selected_grnas = filter_grnas(scored_grnas, args)
    
    # Output results
    output_results(selected_grnas, args, output_dir)
    
    # Generate SHAP plots if requested
    if args.shap == "yes":
        try:
            # Load the model for SHAP analysis
            with open(args.model, 'rb') as f:
                model = pickle.load(f)
            if not isinstance(model, MERF) and hasattr(model, 'predict'):
                generate_shap_plots(model, selected_grnas, output_dir)
            else:
                print("SHAP analysis not supported for this model type")
        except Exception as e:
            print(f"Error during SHAP analysis: {str(e)}")
    
    # Calculate and report execution time
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Pipeline execution completed in {execution_time:.2f} seconds")
    logging.info(f"Pipeline completed in {execution_time:.2f} seconds")
    print(f"Results saved in {output_dir}")

if __name__ == "__main__":
    main()