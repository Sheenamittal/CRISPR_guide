"""
Step 2: Feature Engineering
Computes molecular features for gRNA sequences
Outputs: features_dataset.csv, feature_statistics.txt, feature_distributions.png
"""

import pandas as pd
import numpy as np
from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp as mt
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add small helper to compute GC% (works with str or Seq)
def compute_gc(seq):
    """Return GC percent (0-100) for a sequence (str or Seq)."""
    if seq is None:
        return float('nan')
    s = str(seq).upper()
    valid_bases = [b for b in s if b in ('A', 'T', 'G', 'C')]
    if len(valid_bases) == 0:
        return float('nan')
    g = valid_bases.count('G')
    c = valid_bases.count('C')
    return 100.0 * (g + c) / len(valid_bases)

def compute_gc_content(df):
    """Compute GC content for guide sequences (creates 'guide_gc_content')"""
    print("Computing GC content...")
    # If old/other casing exists, normalize to 'guide_gc_content'
    if 'guide_gc_content' not in df.columns:
        if 'guide_GC_content' in df.columns:
            # copy existing computed column to standardized name
            df['guide_gc_content'] = df['guide_GC_content']
        else:
            # compute using local helper
            df['guide_gc_content'] = df['sequence'].apply(compute_gc)

    print(f"  Mean GC content: {df['guide_gc_content'].mean():.2f}%")
    print(f"  GC content range: {df['guide_gc_content'].min():.2f}% - {df['guide_gc_content'].max():.2f}%")
    return df

def compute_melting_temperature(df):
    """Compute melting temperature as MFE proxy"""
    print("\nComputing melting temperature (MFE proxy)...")
    
    def simple_mfe_hybrid(gRNA_seq):
        try:
            gRNA = Seq(gRNA_seq)
            return mt.Tm_GC(gRNA)
        except:
            return np.nan
    
    df['MFE_hybrid_full'] = df['sequence'].apply(simple_mfe_hybrid)
    
    valid_mfe = df['MFE_hybrid_full'].notna().sum()
    print(f"  Valid MFE calculations: {valid_mfe}/{len(df)}")
    print(f"  Mean MFE: {df['MFE_hybrid_full'].mean():.2f}")
    print(f"  MFE range: {df['MFE_hybrid_full'].min():.2f} - {df['MFE_hybrid_full'].max():.2f}")
    
    return df

def normalize_target(df):
    """Normalize log2FC to 0-1 range"""
    print("\nNormalizing log2FC...")
    
    min_val = df['log2FC'].min()
    max_val = df['log2FC'].max()
    
    df['normalized_log2FC'] = (df['log2FC'] - min_val) / (max_val - min_val)
    
    print(f"  Original range: {min_val:.3f} to {max_val:.3f}")
    print(f"  Normalized range: {df['normalized_log2FC'].min():.3f} to {df['normalized_log2FC'].max():.3f}")
    
    return df

def compute_distance_features(df):
    """Compute distance to start codon"""
    print("\nComputing distance features...")
    
    if 'distance_start_codon' not in df.columns or df['distance_start_codon'].isna().any():
        # Check if required columns exist
        required_cols = ['genome_pos_5_end', 'genome_pos_3_end', 'start', 'strand', 'guide_strand']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"  Warning: Missing columns {missing_cols}. Creating placeholder distance features.")
            df['distance_start_codon'] = 0
            df['distance_start_codon_perc'] = 0
        else:
            df['distance_start_codon'] = df.apply(
                lambda row: abs(row['genome_pos_5_end'] - row['start']) 
                if row['strand'] == row['guide_strand'] 
                else abs(row['genome_pos_3_end'] - row['start']), 
                axis=1
            )
            
            if 'gene_length' in df.columns:
                df['distance_start_codon_perc'] = df['distance_start_codon'] / df['gene_length']
            else:
                print("  Warning: 'gene_length' not found. Computing from start/end positions.")
                df['gene_length'] = abs(df['end'] - df['start'])
                df['distance_start_codon_perc'] = df['distance_start_codon'] / df['gene_length']
    
    print(f"  Mean distance: {df['distance_start_codon'].mean():.0f} bp")
    print(f"  Mean relative distance: {df['distance_start_codon_perc'].mean():.2%}")
    
    return df

def compute_sequence_features(df):
    """Compute additional sequence-based features"""
    print("\nComputing additional sequence features...")
    
    # Sequence length
    df['sequence_length'] = df['sequence'].apply(len)
    print(f"  Sequence length range: {df['sequence_length'].min()} - {df['sequence_length'].max()}")
    
    # A, T, G, C content individually
    df['A_content'] = df['sequence'].apply(lambda x: x.count('A') / len(x) * 100)
    df['T_content'] = df['sequence'].apply(lambda x: x.count('T') / len(x) * 100)
    df['G_content'] = df['sequence'].apply(lambda x: x.count('G') / len(x) * 100)
    df['C_content'] = df['sequence'].apply(lambda x: x.count('C') / len(x) * 100)
    
    # PAM type
    if 'PAM' in df.columns:
        df['PAM_type'] = df['PAM'].apply(lambda x: x[:3] if len(x) >= 3 else x)
        print(f"  Unique PAM types: {df['PAM_type'].nunique()}")
    
    return df

def generate_feature_statistics(df, output_file='feature_statistics.txt'):
    """Generate detailed feature statistics"""
    print("\nGenerating feature statistics...")
    
    feature_cols = ['guide_gc_content', 'MFE_hybrid_full', 'distance_start_codon', 
                   'distance_start_codon_perc', 'gene_expression_min', 'gene_expression_max',
                   'A_content', 'T_content', 'G_content', 'C_content', 
                   'log2FC', 'normalized_log2FC']
    
    # Filter to existing columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    with open(output_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("STEP 2: FEATURE ENGINEERING STATISTICS\n")
        f.write("=" * 60 + "\n\n")
        
        for col in feature_cols:
            f.write(f"\n{col}:\n")
            f.write(f"  Count: {df[col].count()}\n")
            f.write(f"  Mean: {df[col].mean():.4f}\n")
            f.write(f"  Std: {df[col].std():.4f}\n")
            f.write(f"  Min: {df[col].min():.4f}\n")
            f.write(f"  25%: {df[col].quantile(0.25):.4f}\n")
            f.write(f"  50%: {df[col].quantile(0.50):.4f}\n")
            f.write(f"  75%: {df[col].quantile(0.75):.4f}\n")
            f.write(f"  Max: {df[col].max():.4f}\n")
            f.write(f"  Missing: {df[col].isna().sum()}\n")
        
        # Correlation with target
        f.write("\n" + "=" * 60 + "\n")
        f.write("CORRELATION WITH log2FC:\n")
        f.write("=" * 60 + "\n")
        correlations = df[feature_cols].corrwith(df['log2FC']).sort_values(ascending=False)
        for feature, corr in correlations.items():
            if feature != 'log2FC' and not pd.isna(corr):
                f.write(f"{feature}: {corr:.4f}\n")
    
    print(f"Feature statistics saved to {output_file}")

def plot_feature_distributions(df, output_file='feature_distributions.png'):
    """Create distribution plots for key features"""
    print("\nGenerating feature distribution plots...")
    
    feature_cols = ['guide_gc_content', 'MFE_hybrid_full', 'distance_start_codon_perc', 
                   'log2FC', 'normalized_log2FC']
    
    # Filter to existing columns and remove NaN
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    n_features = len(feature_cols)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(feature_cols):
        data = df[col].dropna()
        axes[i].hist(data, bins=50, edgecolor='black', alpha=0.7)
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel('Frequency', fontsize=10)
        axes[i].set_title(f'Distribution of {col}', fontsize=11)
        axes[i].grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f'Mean: {data.mean():.2f}\nStd: {data.std():.2f}'
        axes[i].text(0.02, 0.98, stats_text, transform=axes[i].transAxes,
                    verticalalignment='top', bbox=dict(boxstyle='round', 
                    facecolor='wheat', alpha=0.5), fontsize=8)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Feature distributions saved to {output_file}")

def main():
    """Main execution function"""
    print("=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)
    
    # Load cleaned dataset
    df = pd.read_csv('cleaned_dataset.csv')
    print(f"\nLoaded dataset shape: {df.shape}")
    
    # Compute features
    df = compute_gc_content(df)
    df = compute_melting_temperature(df)
    df = normalize_target(df)
    df = compute_distance_features(df)
    df = compute_sequence_features(df)
    
    # Handle missing values
    print("\nHandling missing values...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    print("  Filled numeric NaN values with 0")
    
    # Save dataset with features
    output_file = 'features_dataset.csv'
    df.to_csv(output_file, index=False)
    print(f"\nDataset with features saved to {output_file}")
    
    # Generate statistics and plots
    generate_feature_statistics(df)
    plot_feature_distributions(df)
    
    # Display sample features
    print("\n" + "=" * 60)
    print("SAMPLE FEATURES (first 5 rows):")
    print("=" * 60)
    display_cols = ['sequence', 'log2FC', 'guide_gc_content', 'MFE_hybrid_full', 'distance_start_codon']
    display_cols = [col for col in display_cols if col in df.columns]
    print(df[display_cols].head())
    
    print("\n" + "=" * 60)
    print("STEP 2 COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Output files:")
    print(f"  1. {output_file}")
    print(f"  2. feature_statistics.txt")
    print(f"  3. feature_distributions.png")

if __name__ == "__main__":
    main()