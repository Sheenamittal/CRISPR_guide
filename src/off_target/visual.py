#!/usr/bin/env python3
"""
plot_offtargets_individual.py

Generate individual off-target visualizations (histogram, cumulative distribution,
weighted score histogram, and violin comparison) from an off-target summary table.

Expected input columns (any subset will be handled gracefully):
 - sequence (optional)
 - offtarget_count_m0   : number of perfect-match off-targets (int)
 - offtarget_count_m1   : number of <=1 mismatch off-targets (int)
 - offtarget_count_m2   : number of <=2 mismatches off-targets (int)
 - weighted_offtarget_score : numeric weighted score (float)
 - min_offtarget_edit_distance : integer edit distance (optional)
 - is_unique_guide (optional)
 
The script writes 4 PNG files into --outdir (created if missing).
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set(style="whitegrid", context="notebook", font_scale=1.1)

def safe_read(path):
    ext = str(path).lower()
    if ext.endswith('.tsv') or ext.endswith('.txt'):
        return pd.read_csv(path, sep='\t', low_memory=False)
    elif ext.endswith('.csv'):
        return pd.read_csv(path, low_memory=False)
    else:
        # try csv, then tsv
        try:
            return pd.read_csv(path, low_memory=False)
        except Exception:
            return pd.read_csv(path, sep='\t', low_memory=False)

def ensure_int_column(df, col):
    if col not in df.columns:
        df[col] = 0
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    return df

def ensure_float_column(df, col):
    if col not in df.columns:
        df[col] = 0.0
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    return df

def plot_histogram_counts(df, outpath):
    """Histogram of off-target counts per guide for m0, m1, m2 (separate panels)."""
    plt.figure(figsize=(10, 4.5))
    cols = ['offtarget_count_m0', 'offtarget_count_m1', 'offtarget_count_m2']
    n_plots = len(cols)
    for i, col in enumerate(cols, 1):
        ax = plt.subplot(1, n_plots, i)
        data = df[df[col] > 0][col]
        if len(data) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
            ax.set_title(col)
            ax.set_xlabel('Count')
            ax.set_yscale('log')
            continue
        # use log bins for long-tail distributions
        max_val = int(data.max())
        bins = np.unique(np.ceil(np.logspace(0, np.log10(max(max_val,1)+1), 40))).astype(int)
        bins = np.clip(bins, 1, None)
        ax.hist(data, bins=bins, color='#4C72B0', alpha=0.8, edgecolor='k')
        ax.set_xscale('log')
        ax.set_xlabel('Off-target count (log scale)')
        ax.set_ylabel('Number of guides')
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()

def plot_cumulative(df, outpath):
    """Cumulative plot: guides sorted by off-target count (for m0, m1, m2)."""
    df_unique = df.copy()
    cols = ['offtarget_count_m0', 'offtarget_count_m1', 'offtarget_count_m2']
    plt.figure(figsize=(8, 6))
    for col, color, label in zip(cols, ['#e74c3c', '#f39c12', '#3498db'], ['m0 (perfect)', 'm1 (≤1 MM)', 'm2 (≤2 MM)']):
        if col not in df_unique.columns:
            continue
        y = np.sort(df_unique[col].values)
        x = np.arange(1, len(y) + 1)
        plt.plot(x, y, label=label, color=color, linewidth=2, alpha=0.9)
    plt.yscale('log')
    plt.xlabel('Guides (sorted by off-target count)')
    plt.ylabel('Number of off-targets (log scale)')
    plt.title('Cumulative Off-target Distribution')
    plt.legend()
    plt.grid(True, which='both', ls='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()

def plot_weighted_score(df, outpath):
    """Distribution histogram for weighted_offtarget_score (log y)."""
    col = 'weighted_offtarget_score'
    if col not in df.columns or df[col].dropna().size == 0:
        # no data -> create empty plot with message
        plt.figure(figsize=(6,4))
        plt.text(0.5, 0.5, 'No weighted_offtarget_score available', ha='center', va='center')
        plt.axis('off')
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close()
        return
    data = df[df[col] > 0][col]
    plt.figure(figsize=(8,5))
    bins = 50
    plt.hist(data, bins=bins, color='#9b59b6', alpha=0.8, edgecolor='k')
    plt.yscale('log')
    plt.xlabel('Weighted off-target score')
    plt.ylabel('Number of guides (log scale)')
    plt.title('Weighted Off-target Score Distribution')
    # stats box
    textstr = f'Mean: {data.mean():.3f}\nMedian: {data.median():.3f}\nMax: {data.max():.3f}'
    plt.gca().text(0.95, 0.95, textstr, transform=plt.gca().transAxes,
                   fontsize=9, va='top', ha='right', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()

def plot_violin_mismatch_levels(df, outpath):
    """Violin plot comparing off-target counts for guides that have >0 counts at each mismatch level."""
    # prepare three series
    series = []
    labels = []
    for col, lab in [('offtarget_count_m0', 'Perfect (m0)'), ('offtarget_count_m1', '≤1 MM (m1)'), ('offtarget_count_m2', '≤2 MM (m2)')]:
        if col in df.columns:
            vals = df[df[col] > 0][col].values
            if len(vals) > 0:
                series.append(vals)
                labels.append(lab)
    plt.figure(figsize=(7,5))
    if len(series) == 0:
        plt.text(0.5, 0.5, 'No off-target count data', ha='center', va='center')
        plt.axis('off')
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close()
        return
    # seaborn violin expects a DataFrame
    violin_df = pd.DataFrame({'value': np.concatenate(series),
                              'group': np.concatenate([[l]*len(s) for l, s in zip(labels, series)])})
    order = labels
    sns.violinplot(x='group', y='value', data=violin_df, order=order, inner='quartile', palette=['#e74c3c','#f39c12','#3498db'])
    plt.yscale('log')
    plt.ylabel('Off-target count (log scale)')
    plt.xlabel('')
    plt.title('Off-target Distribution by Mismatch Level')
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Plot off-target visualizations (individual figures).")
    parser.add_argument('input', help="Path to off-target summary table (tsv/csv).")
    parser.add_argument('--outdir', default='offtarget_plots', help="Output directory for plots.")
    args = parser.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}")
        sys.exit(1)

    df = safe_read(input_path)

    # Normalize column names (lowercase)
    df.columns = [c.strip() for c in df.columns]
    # standardize expected columns to the names used in the plotting functions:
    # try to detect variants (e.g., 'm0_count', 'offtarget_m0', etc.)
    col_map = {}
    for c in df.columns:
        lc = c.lower()
        if 'm0' in lc and ('off' in lc or 'target' in lc or 'count' in lc):
            col_map[c] = 'offtarget_count_m0'
        if 'm1' in lc and ('off' in lc or 'target' in lc or 'count' in lc):
            col_map[c] = 'offtarget_count_m1'
        if 'm2' in lc and ('off' in lc or 'target' in lc or 'count' in lc):
            col_map[c] = 'offtarget_count_m2'
        if 'weighted' in lc and ('score' in lc or 'off' in lc):
            col_map[c] = 'weighted_offtarget_score'
        if 'min' in lc and ('edit' in lc or 'distance' in lc):
            col_map[c] = 'min_offtarget_edit_distance'
        if 'unique' in lc and ('guide' in lc or 'is_unique' in lc):
            col_map[c] = 'is_unique_guide'
    if col_map:
        df = df.rename(columns=col_map)

    # Ensure integer columns exist and are numeric
    for col in ['offtarget_count_m0', 'offtarget_count_m1', 'offtarget_count_m2']:
        df = ensure_int_column(df, col)
    df = ensure_float_column(df, 'weighted_offtarget_score')
    # optionally ensure min edit distance
    if 'min_offtarget_edit_distance' in df.columns:
        df['min_offtarget_edit_distance'] = pd.to_numeric(df['min_offtarget_edit_distance'], errors='coerce').fillna(-1).astype(int)

    # Plot 1: histogram panels
    plot_histogram_counts(df, outdir / 'offtargets_histogram.png')

    # Plot 2: cumulative plot
    plot_cumulative(df, outdir / 'offtargets_cumulative.png')

    # Plot 3: weighted score histogram
    plot_weighted_score(df, outdir / 'weighted_offtarget_score_dist.png')

    # Plot 4: violin comparison
    plot_violin_mismatch_levels(df, outdir / 'offtargets_violin.png')

    print(f"Saved plots to {outdir.resolve()}")

if __name__ == '__main__':
    main()
