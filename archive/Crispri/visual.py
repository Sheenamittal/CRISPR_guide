# ================================================================
# File: analyze_crispri_results.py
# Description: Generate performance comparison plots for CRISPRI models
# ================================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Load data
file_path = "/Users/sheenamittal/Desktop/work /MyProjects/Crispri/CRISPRI RESULTS.xlsx"
df = pd.read_excel(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Identify baseline column
baseline_col = "MERF(previous sem)"
if baseline_col not in df.columns:
    raise ValueError(f"'{baseline_col}' column not found in file.")

# Output directory
output_dir = "crispri_analysis_plots"
os.makedirs(output_dir, exist_ok=True)

# 1️⃣ Metric-wise Comparison
for metric in df.index:
    data = df.loc[metric].reset_index() if isinstance(df.index, pd.MultiIndex) else df.loc[metric]
    data = df.T.reset_index()
    data.columns = ["Model", "Value"]
    data["Metric"] = metric
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x="Model", y=metric, data=df.reset_index(), palette=[
        "#FFB000" if c == baseline_col else "#5DADE2" for c in df.columns
    ])
    plt.title(f"Metric Comparison: {metric}", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"metric_comparison_{metric}.png"), dpi=300)
    plt.close()

# 2️⃣ Overall Model Comparison (Mean Performance)
model_means = df.mean().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
colors = ["#FFB000" if m == baseline_col else "#5DADE2" for m in model_means.index]
sns.barplot(x=model_means.index, y=model_means.values, palette=colors)
plt.title("Overall Model Performance (Mean Across Metrics)", fontsize=14)
plt.ylabel("Average Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "overall_model_comparison.png"), dpi=300)
plt.close()

# 3️⃣ Variability Across Metrics (Boxplot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, palette=["#FFB000" if c == baseline_col else "#5DADE2" for c in df.columns])
plt.title("Performance Variability Across Metrics per Model", fontsize=14)
plt.ylabel("Metric Value")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "model_variability_boxplot.png"), dpi=300)
plt.close()

# 4️⃣ Correlation Heatmap
plt.figure(figsize=(8, 6))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Model Performance Correlation Heatmap", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "model_correlation_heatmap.png"), dpi=300)
plt.close()

print(f"✅ All plots saved in: {output_dir}")
