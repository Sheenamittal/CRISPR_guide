import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create results directory
RESULTS_DIR = "pasteur_results_RandomForest"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load dataset
data_url = "https://gitlab.pasteur.fr/dbikard/badSeed_public/raw/master/screen_data.csv"
cui2018data = pd.read_csv(data_url, index_col=0)
cui2018data = cui2018data[cui2018data.ntargets == 1]

# Group by gene
geneDF = cui2018data.loc[cui2018data.coding == True, ["gene", "fit75"]].groupby("gene").agg([len, np.median, np.mean, np.std])
geneDF.to_csv(os.path.join(RESULTS_DIR, "gene_statistics.csv"))

# Add gene statistics to original dataframe
for g in geneDF.index:
    cui2018data.loc[cui2018data.gene == g, "gene_median"] = geneDF.loc[g].fit75["median"]
    cui2018data.loc[cui2018data.gene == g, "gene_mean"] = geneDF.loc[g].fit75["mean"]
    cui2018data.loc[cui2018data.gene == g, "gene_std"] = geneDF.loc[g].fit75["std"]

responsive_genes = geneDF[(geneDF.fit75.len > 4) & (geneDF.fit75["median"] < -2)].index
responsive_genes.to_series().to_csv(os.path.join(RESULTS_DIR, "responsive_genes.csv"))

data3 = cui2018data.loc[(cui2018data.coding == True) & cui2018data.gene.isin(responsive_genes)].copy()
data3["activity"] = data3.gene_median - data3.fit75

# One-hot encoding of sequences
def encode(seq):
    bases = ["A", "T", "G", "C"]
    return np.array([[int(b == p) for b in seq] for p in bases])

def encode_seqarr(seq, r):
    return np.array([encode(''.join([s[i] for i in r])).reshape(-1) for s in seq])

# Extract features and target
X = encode_seqarr(data3["seq"], list(range(34, 41)) + list(range(43, 59)))
y = data3["activity"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
models = {
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    pearson = pearsonr(y_test, y_pred)[0]
    spearman = spearmanr(y_test, y_pred)[0]
    results.append([name, mae, mse, rmse, r2, pearson, spearman])
    pickle.dump(model, open(os.path.join(RESULTS_DIR, f"{name.replace(' ', '_')}.pkl"), "wb"))

# Save results
results_df = pd.DataFrame(results, columns=["Model", "MAE", "MSE", "RMSE", "R2", "Pearson", "Spearman"])
results_df.to_csv(os.path.join(RESULTS_DIR, "model_results.csv"), index=False)

# Plot Actual vs Predicted distribution
plt.figure(figsize=(8, 6))
sns.histplot(y_test, color="blue", label="Actual Activity", alpha=0.6)
sns.histplot(models["Random Forest"].predict(X_test), color="orange", label="Predicted Activity", alpha=0.6)
plt.legend()
plt.title("Distribution of Actual vs Predicted Activity")
plt.savefig(os.path.join(RESULTS_DIR, "actual_vs_predicted.png"))
plt.show()
