import pandas
from merf import MERF
import sklearn.model_selection
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from scipy.stats import spearmanr, pearsonr, ttest_rel, wilcoxon
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import defaultdict
import os
import itertools
import logging
import pickle
import statistics
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.utils import resample
from sklearn.model_selection import learning_curve
from sklearn.calibration import calibration_curve
warnings.filterwarnings('ignore')

# Enhanced plotting parameters
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif']='Arial'
mpl.rcParams['font.size']=14
mpl.rcParams['legend.title_fontsize']=10
mpl.rcParams['legend.fontsize']=10
mpl.rcParams['xtick.labelsize']=12
mpl.rcParams['ytick.labelsize']=12
mpl.rcParams['figure.figsize']=[8,6]

import time
start=time.time()

import argparse
import sys

class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

parser = MyParser(usage='python %(prog)s datasets [options]',formatter_class=argparse.RawTextHelpFormatter,description="""
This is used to separate gene and guide effects using MERF with proper gene-level cross-validation.

Example: python MERF_crispri.py -training 0,1,2 --enhanced_validation
                  """)
parser.add_argument("-training", type=str, default='0,1,2', 
                    help="Which datasets to use (0: E75 Rousset, 1: E18 Cui, 2: Wang)")
parser.add_argument("-o", "--output", default="results_enhanced", help="output folder name")
parser.add_argument("-c", "--choice", default="", help="Model variant (CAI/pasteur)")
parser.add_argument("-s", "--split", default='gene', help="train-test split strategy")
parser.add_argument("-F", "--feature_set", default='all',type=str, help="feature set for training")
parser.add_argument("-f","--folds", type=int, default=10, help="Fold of cross validation")
parser.add_argument("-t","--test_size", type=float, default=0.2, help="Test size for validation split")
parser.add_argument("-r","--random_seed", type=int, default=111, help="random seed")
parser.add_argument("-m","--model", type=str, default='hyperopt', help="tree-based model type")
parser.add_argument("--enhanced_validation", action='store_true', 
                    help="Enable enhanced validation and analysis")
parser.add_argument("--bootstrap_iterations", type=int, default=100,
                    help="Number of bootstrap iterations for feature importance")

args = parser.parse_args()

# Parse arguments
training_sets = [int(i) for i in args.training.split(",")] if ',' in args.training else [int(args.training)]
output_file_name = args.output
enhanced_validation = args.enhanced_validation
bootstrap_iterations = args.bootstrap_iterations

# Create output directory
try:
    os.mkdir(output_file_name)
except:
    overwrite = input("File exists, do you want to overwrite? (y/n): ")
    if overwrite == "y":
        os.system(f"rm -r {output_file_name}")
        os.mkdir(output_file_name)
    elif overwrite == "n":
        output_file_name = input("Please give a new output file name: ")
        os.mkdir(output_file_name)
    else:
        print("Invalid choice. Aborting.")
        sys.exit()

# Setup logging
logging_file = f"{output_file_name}/enhanced_log.txt"
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(filename=logging_file, format='%(asctime)s - %(message)s', level=logging.INFO)

# Dataset paths
datasets = ['0_Datasets/E75_Rousset.csv','0_Datasets/E18_Cui.csv','0_Datasets/Wang_dataset.csv']
training_set_list = {
    tuple([0]): "E75 Rousset", tuple([1]): "E18 Cui", tuple([2]): "Wang",
    tuple([0,1]): "E75 Rousset & E18 Cui", tuple([0,2]): "E75 Rousset & Wang",
    tuple([1,2]): "E18 Cui & Wang", tuple([0,1,2]): "all 3 datasets"
}

def log_and_print(message):
    """Log and print messages"""
    print(message)
    logging.info(message)

def self_encode(sequence):
    """One-hot encoding for single nucleotide features"""
    integer_encoded = np.zeros([len(sequence), 4], dtype=np.float64)
    nts = ['A', 'T', 'C', 'G']
    for i in range(len(sequence)):
        if sequence[i] in nts:
            integer_encoded[i, nts.index(sequence[i])] = 1
        else:
            # Handle ambiguous nucleotides with uniform distribution
            integer_encoded[i, :] = 0.25
    return integer_encoded.flatten()

def calculate_confidence_interval(data, confidence=0.95):
    """Calculate confidence interval for data"""
    n = len(data)
    mean = np.mean(data)
    std_err = np.std(data) / np.sqrt(n)
    margin = std_err * 1.96  # 95% CI
    return mean - margin, mean + margin

def bootstrap_feature_importance(X, y, groups, n_iterations=100):
    """Calculate bootstrap confidence intervals for feature importance"""
    log_and_print("Calculating bootstrap feature importance...")
    
    importances = []
    for i in range(n_iterations):
        # Bootstrap sampling maintaining group structure
        unique_groups = np.unique(groups)
        boot_groups = resample(unique_groups, random_state=i)
        
        boot_indices = []
        boot_y = []
        boot_X = []
        boot_groups_new = []
        
        for group in boot_groups:
            group_indices = np.where(groups == group)[0]
            boot_indices.extend(group_indices)
            
        boot_X = X[boot_indices]
        boot_y = y[boot_indices]
        boot_groups_new = groups[boot_indices]
        
        # Fit model on bootstrap sample
        rf = RandomForestRegressor(n_estimators=100, random_state=i)
        rf.fit(boot_X, boot_y)
        importances.append(rf.feature_importances_)
    
    importances = np.array(importances)
    mean_importance = np.mean(importances, axis=0)
    std_importance = np.std(importances, axis=0)
    ci_lower = np.percentile(importances, 2.5, axis=0)
    ci_upper = np.percentile(importances, 97.5, axis=0)
    
    return mean_importance, std_importance, ci_lower, ci_upper

def plot_learning_curves(estimator, X, y, groups, cv_splits, output_dir):
    """Plot learning curves to assess overfitting"""
    log_and_print("Generating learning curves...")
    
    # Create gene-based CV
    unique_genes = np.unique(groups)
    gene_cv = sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=111)
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    train_scores_all = []
    val_scores_all = []
    train_sizes_abs = []
    
    for train_genes, val_genes in gene_cv.split(unique_genes):
        train_gene_set = unique_genes[train_genes]
        val_gene_set = unique_genes[val_genes]
        
        train_mask = np.isin(groups, train_gene_set)
        val_mask = np.isin(groups, val_gene_set)
        
        X_train_full = X[train_mask]
        y_train_full = y[train_mask]
        X_val = X[val_mask]
        y_val = y[val_mask]
        
        train_scores_fold = []
        val_scores_fold = []
        
        for train_size in train_sizes:
            n_samples = int(train_size * len(X_train_full))
            train_indices = np.random.choice(len(X_train_full), n_samples, replace=False)
            
            X_train_sub = X_train_full[train_indices]
            y_train_sub = y_train_full[train_indices]
            
            estimator.fit(X_train_sub, y_train_sub)
            
            train_pred = estimator.predict(X_train_sub)
            val_pred = estimator.predict(X_val)
            
            train_score = r2_score(y_train_sub, train_pred)
            val_score = r2_score(y_val, val_pred)
            
            train_scores_fold.append(train_score)
            val_scores_fold.append(val_score)
        
        train_scores_all.append(train_scores_fold)
        val_scores_all.append(val_scores_fold)
        train_sizes_abs = [int(ts * len(X_train_full)) for ts in train_sizes]
    
    train_scores_mean = np.mean(train_scores_all, axis=0)
    train_scores_std = np.std(train_scores_all, axis=0)
    val_scores_mean = np.mean(val_scores_all, axis=0)
    val_scores_std = np.std(val_scores_all, axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes_abs, train_scores_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(train_sizes_abs, 
                     train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, 
                     alpha=0.1, color='blue')
    
    plt.plot(train_sizes_abs, val_scores_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(train_sizes_abs,
                     val_scores_mean - val_scores_std,
                     val_scores_mean + val_scores_std,
                     alpha=0.1, color='red')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('R² Score')
    plt.title('Learning Curves - Training vs Validation Performance')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/learning_curves.svg', dpi=400, bbox_inches='tight')
    plt.close()

def plot_residual_analysis(y_true, y_pred, groups, output_dir):
    """Plot residual analysis"""
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6)
    axes[0, 0].axhline(y=0, color='red', linestyle='--')
    axes[0, 0].set_xlabel('Predicted Values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('Residuals vs Predicted')
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Q-Q Plot of Residuals')
    
    # Histogram of residuals
    axes[1, 0].hist(residuals, bins=30, alpha=0.7)
    axes[1, 0].set_xlabel('Residuals')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Residuals')
    
    # Residuals by gene (sample of genes)
    unique_genes = np.unique(groups)
    sample_genes = np.random.choice(unique_genes, min(20, len(unique_genes)), replace=False)
    
    gene_residuals = []
    gene_labels = []
    for gene in sample_genes:
        gene_mask = groups == gene
        gene_residuals.extend(residuals[gene_mask])
        gene_labels.extend([gene] * np.sum(gene_mask))
    
    gene_df = pandas.DataFrame({'Gene': gene_labels, 'Residuals': gene_residuals})
    sns.boxplot(data=gene_df, x='Gene', y='Residuals', ax=axes[1, 1])
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].set_title('Residuals by Gene (Sample)')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/residual_analysis.svg', dpi=400, bbox_inches='tight')
    plt.close()

def cross_dataset_validation(X_df, gene_features, guide_features, training_sets, output_dir):
    """Perform cross-dataset validation"""
    log_and_print("Performing cross-dataset validation...")
    
    results = defaultdict(list)
    
    for train_dataset in training_sets:
        for test_dataset in training_sets:
            if train_dataset != test_dataset:
                # Prepare training data
                train_data = X_df[X_df['dataset'] == train_dataset]
                test_data = X_df[X_df['dataset'] == test_dataset]
                
                if len(train_data) == 0 or len(test_data) == 0:
                    continue
                
                X_train = np.array(train_data[guide_features])
                y_train = np.array(train_data['log2FC'])
                Z_train = np.array(train_data[gene_features])
                # keep clusters as pandas Series for MERF
                clusters_train = train_data['clusters']
                
                X_test = np.array(test_data[guide_features])
                y_test = np.array(test_data['log2FC'])
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train model
                estimator = RandomForestRegressor(n_estimators=200, random_state=111)
                mrf = MERF(estimator, max_iterations=10)
                
                try:
                    # pass pandas Series slices (or Series) for clusters to MERF.fit
                    # use small validation split from training Series (keep as Series)
                    val_count = len(X_train_scaled)//5
                    mrf.fit(X_train_scaled, Z_train, clusters_train, y_train, 
                           X_train_scaled[:val_count], 
                           Z_train[:val_count], 
                           clusters_train.iloc[:val_count] if hasattr(clusters_train, "iloc") else clusters_train[:val_count], 
                           y_train[:val_count])
                    
                    y_pred = mrf.trained_fe_model.predict(X_test_scaled)
                    
                    spearman_r = spearmanr(y_test, y_pred)[0]
                    pearson_r = pearsonr(y_test, y_pred)[0]
                    r2 = r2_score(y_test, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                    
                    results['train_dataset'].append(train_dataset)
                    results['test_dataset'].append(test_dataset)
                    results['spearman_r'].append(spearman_r)
                    results['pearson_r'].append(pearson_r)
                    results['r2'].append(r2)
                    results['rmse'].append(rmse)
                    
                except Exception as e:
                    log_and_print(f"Error in cross-dataset validation {train_dataset}->{test_dataset}: {e}")
                    continue
    
    # Save results
    results_df = pandas.DataFrame(results)
    results_df.to_csv(f'{output_dir}/cross_dataset_validation.csv', index=False)
    
    # Plot heatmap
    if len(results_df) > 0:
        pivot_r2 = results_df.pivot(index='train_dataset', columns='test_dataset', values='r2')
        pivot_spearman = results_df.pivot(index='train_dataset', columns='test_dataset', values='spearman_r')
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        sns.heatmap(pivot_r2, annot=True, cmap='viridis', ax=axes[0])
        axes[0].set_title('Cross-Dataset R² Scores')
        axes[0].set_xlabel('Test Dataset')
        axes[0].set_ylabel('Train Dataset')
        
        sns.heatmap(pivot_spearman, annot=True, cmap='viridis', ax=axes[1])
        axes[1].set_title('Cross-Dataset Spearman Correlation')
        axes[1].set_xlabel('Test Dataset')
        axes[1].set_ylabel('Train Dataset')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cross_dataset_heatmap.svg', dpi=400, bbox_inches='tight')
        plt.close()
    
    return results_df

# Load and prepare data (using existing DataFrame_input function)
def DataFrame_input(df):
    # ... (keeping the existing function but with minor improvements)
    df = df[(df['gene_essentiality']==1)&(df['intergenic']==0)&(df['coding_strand']==1)]
    df = df.dropna()
    log_and_print(f"Number of guides for essential genes: {df.shape[0]}")
    
    # Calculate medians and guide counts
    for dataset in range(len(set(df['dataset']))):
        dataset_df = df[df['dataset']==dataset]
        for geneid in list(set(dataset_df['geneid'])):
            gene_df = dataset_df[dataset_df['geneid']==geneid]
            median = statistics.median(gene_df['log2FC'])
            for j in gene_df.index:
                df.at[j,'median'] = median
                df.at[j,'nr_guides'] = gene_df.shape[0]
    
    # Filter genes with sufficient guides
    df = df[df['nr_guides'] >= 5]
    log_and_print(f"Number of guides after filtering: {df.shape[0]}")
    
    # One-hot encode sequences
    sequence_encoded = []
    numbers_dataset = len(set(df['dataset']))
    
    for i in df.index:
        df.at[i,'geneid'] = int(df['geneid'][i][1:]) if isinstance(df['geneid'][i], str) and df['geneid'][i].startswith('b') else df['geneid'][i]
        sequence_encoded.append(self_encode(df['sequence_30nt'][i]))
        df.at[i,'intercept'] = 1
        
        # Dummy encode dataset
        for dataset in range(1, numbers_dataset):
            if df['dataset'][i] == dataset:
                df.at[i,f'dataset_{dataset}'] = 1
            else:
                df.at[i,f'dataset_{dataset}'] = 0
    
    # Define features
    guideids = np.array(list(df['geneid']))
    clusters = list(df['geneid'])
    medians = np.array(df['median'])
    dataset_col = np.array(df['dataset'])
    y = np.array(df['log2FC'], dtype=float)
    
    # Drop unwanted features
    drop_features = [
        'dataset','std','nr_guides','median','guideid','log2FC',"intergenic","No.",
        "genename","coding_strand",'geneid',"gene_biotype","gene_strand","gene_5",
        "gene_3","genome_pos_5_end","genome_pos_3_end","guide_strand",'sequence',
        'PAM','sequence_30nt','gene_essentiality','off_target_90_100',
        'off_target_80_90','off_target_70_80','off_target_60_70','CRISPRoff_score',
        'spacer_self_fold','RNA_DNA_eng','DNA_DNA_opening'
    ]
    
    for feature in drop_features:
        if feature in df.columns:
            df = df.drop(feature, axis=1)
    
    X = df.copy()
    
    # Define gene and guide features
    gene_features = ['intercept','gene_GC_content',"distance_operon","distance_operon_perc",
                    "operon_downstream_genes","ess_gene_operon","gene_length",
                    "gene_expression_min","gene_expression_max"]
    
    for j in range(1, numbers_dataset):
        gene_features.append(f'dataset_{j}')
    
    headers = list(X.columns.values)
    gene_features = [item for item in gene_features if item in headers]
    guide_features = [item for item in headers if item not in gene_features]
    
    X_gene = X[gene_features]
    X_guide_base = X[guide_features]
    X_guide = np.c_[X_guide_base, sequence_encoded]
    
    # Add sequence feature names
    nts = ['A','T','C','G']
    for i in range(30):
        for j in range(len(nts)):
            guide_features.append(f'sequence_{i+1}_{nts[j]}')
    
    X_guide = pandas.DataFrame(data=X_guide, columns=guide_features)
    
    log_and_print(f'Number of Guide features: {len(guide_features)}')
    log_and_print(f'Number of Gene features: {len(gene_features)}')
    
    return X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col

# Main execution
log_and_print(f"Training dataset: {training_set_list[tuple(training_sets)]}")
log_and_print("Loading and processing datasets...")

# Load datasets
rousset = pandas.read_csv(datasets[0], sep="\t")
rousset['dataset'] = [0] * rousset.shape[0]
rousset18 = pandas.read_csv(datasets[1], sep="\t")
rousset18['dataset'] = [1] * rousset18.shape[0]
wang = pandas.read_csv(datasets[2], sep="\t")
wang['dataset'] = [2] * wang.shape[0]

combined = pandas.concat([rousset, rousset18, wang], ignore_index=True)
combined = combined.sample(frac=1, random_state=np.random.seed(111)).reset_index(drop=True)

# Process data
X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col = DataFrame_input(combined)

# Create combined dataframe
X_df = pandas.DataFrame(data=np.c_[X_gene, X_guide, y, clusters, guideids, medians, dataset_col],
                       columns=gene_features + guide_features + ['log2FC', 'clusters', 'guideid', 'median', 'dataset'])
X_df = X_df.loc[:, ~X_df.columns.duplicated()]

# Convert dtypes
dtypes = {}
for feature in X_df.columns.values:
    if feature not in ['clusters']:
        dtypes[feature] = float
X_df = X_df.astype(dtypes)

# Enhanced gene-level cross-validation
log_and_print("Starting enhanced gene-level cross-validation...")

unique_genes = np.unique(X_df['clusters'].values)
gene_kf = sklearn.model_selection.KFold(n_splits=args.folds, shuffle=True, random_state=args.random_seed)

iteration_predictions = defaultdict(list)
performance_metrics = defaultdict(list)

for iteration, (train_gene_idx, test_gene_idx) in enumerate(gene_kf.split(unique_genes)):
    log_and_print(f"Processing fold {iteration + 1}/{args.folds}")
    
    # Get gene sets
    train_genes = unique_genes[train_gene_idx]
    test_genes = unique_genes[test_gene_idx]
    
    # Get corresponding guide indices
    train_mask = X_df['clusters'].isin(train_genes) & X_df['dataset'].isin(training_sets)
    test_mask = X_df['clusters'].isin(test_genes)
    
    train_data = X_df[train_mask]
    test_data = X_df[test_mask]
    
    if len(train_data) == 0 or len(test_data) == 0:
        continue
    
    # Prepare training data
    guide_train_ids, guide_val_ids = sklearn.model_selection.train_test_split(
        train_data['clusters'].unique(), test_size=args.test_size, random_state=args.random_seed
    )
    
    train_subset = train_data[train_data['clusters'].isin(guide_train_ids)]
    val_subset = train_data[train_data['clusters'].isin(guide_val_ids)]
    
    X_train = np.array(train_subset[guide_features])
    y_train = np.array(train_subset['log2FC'])
    Z_train = np.array(train_subset[gene_features])
    # keep clusters as pandas Series instead of numpy array
    clusters_train = train_subset['clusters']
    
    X_val = np.array(val_subset[guide_features])
    y_val = np.array(val_subset['log2FC'])
    Z_val = np.array(val_subset[gene_features])
    clusters_val = val_subset['clusters']
    
    X_test = np.array(test_data[guide_features])
    y_test = np.array(test_data['log2FC'])
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    estimator = RandomForestRegressor(n_estimators=200, random_state=args.random_seed)
    mrf = MERF(estimator, max_iterations=15)
    
    try:
        # pass pandas Series objects directly to MERF.fit
        mrf.fit(X_train_scaled, Z_train, clusters_train, y_train,
               X_val_scaled, Z_val, clusters_val, y_val)
        
        y_pred = mrf.trained_fe_model.predict(X_test_scaled)
        
        # Calculate metrics
        spearman_r, spearman_p = spearmanr(y_test, y_pred)
        pearson_r, pearson_p = pearsonr(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Store results
        iteration_predictions['log2FC'].append(list(y_test))
        iteration_predictions['pred'].append(list(y_pred))
        iteration_predictions['iteration'].append(iteration)
        iteration_predictions['dataset'].append(list(test_data['dataset']))
        iteration_predictions['clusters'].append(list(test_data['clusters']))
        
        performance_metrics['iteration'].append(iteration)
        performance_metrics['spearman_r'].append(spearman_r)
        performance_metrics['spearman_p'].append(spearman_p)
        performance_metrics['pearson_r'].append(pearson_r)
        performance_metrics['pearson_p'].append(pearson_p)
        performance_metrics['r2'].append(r2)
        performance_metrics['rmse'].append(rmse)
        
        # Enhanced validation plots for each fold
        if enhanced_validation and iteration == 0:  # Only for first fold to save time
            plot_residual_analysis(y_test, y_pred, test_data['clusters'].values, output_file_name)
            plot_learning_curves(mrf.trained_fe_model, X_train_scaled, y_train, 
                                clusters_train, 5, output_file_name)
        
        log_and_print(f"Fold {iteration + 1}: R² = {r2:.3f}, Spearman = {spearman_r:.3f}, RMSE = {rmse:.3f}")
        
    except Exception as e:
        log_and_print(f"Error in fold {iteration + 1}: {e}")
        continue

# Enhanced analysis and reporting
performance_df = pandas.DataFrame(performance_metrics)
performance_df.to_csv(f'{output_file_name}/detailed_performance_metrics.csv', index=False)

# Statistical significance tests
if len(performance_df) > 1:
    log_and_print("\n=== PERFORMANCE SUMMARY WITH CONFIDENCE INTERVALS ===")
    
    for metric in ['spearman_r', 'pearson_r', 'r2', 'rmse']:
        values = performance_df[metric].dropna()
        if len(values) > 0:
            mean_val = np.mean(values)
            std_val = np.std(values)
            ci_lower, ci_upper = calculate_confidence_interval(values)
            
            log_and_print(f"{metric.upper()}:")
            log_and_print(f"  Mean ± SD: {mean_val:.4f} ± {std_val:.4f}")
            log_and_print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
            log_and_print("")

# Feature importance analysis with bootstrap
if enhanced_validation:
    log_and_print("Performing enhanced feature importance analysis...")
    
    # Get all data for feature importance
    all_data = X_df[X_df['dataset'].isin(training_sets)]
    X_all = np.array(all_data[guide_features])
    y_all = np.array(all_data['log2FC'])
    groups_all = np.array(all_data['clusters'])
    
    # Bootstrap feature importance
    mean_importance, std_importance, ci_lower, ci_upper = bootstrap_feature_importance(
        X_all, y_all, groups_all, bootstrap_iterations
    )
    
    # Create feature importance plot with confidence intervals
    feature_names = guide_features
    importance_df = pandas.DataFrame({
        'feature': feature_names,
        'importance': mean_importance,
        'std': std_importance,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    })
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    # Plot top 20 features with error bars
    top_features = importance_df.head(20)
    
    plt.figure(figsize=(12, 8))
    plt.errorbar(range(len(top_features)), top_features['importance'], 
                yerr=[top_features['importance'] - top_features['ci_lower'],
                      top_features['ci_upper'] - top_features['importance']],
                fmt='o', capsize=5)
    plt.xticks(range(len(top_features)), top_features['feature'], rotation=45, ha='right')
    plt.ylabel('Feature Importance')
    plt.title('Feature Importance with 95% Confidence Intervals (Bootstrap)')
    plt.tight_layout()
    plt.savefig(f'{output_file_name}/bootstrap_feature_importance.svg', dpi=400, bbox_inches='tight')
    plt.close()
    
    importance_df.to_csv(f'{output_file_name}/bootstrap_feature_importance.csv', index=False)

# Cross-dataset validation
if enhanced_validation:
    cross_dataset_results = cross_dataset_validation(X_df, gene_features, guide_features, 
                                                   training_sets, output_file_name)

# Gene-level performance analysis
log_and_print("Analyzing gene-level performance...")
iteration_predictions_df = pandas.DataFrame(iteration_predictions)

gene_performance = defaultdict(list)
for idx, row in iteration_predictions_df.iterrows():
    y_true = row['log2FC']
    y_pred = row['pred']
    clusters = row['clusters']
    
    # Calculate per-gene correlations
    unique_clusters = list(set(clusters))
    for cluster in unique_clusters:
        cluster_mask = [c == cluster for c in clusters]
        cluster_true = [y_true[i] for i, mask in enumerate(cluster_mask) if mask]
        cluster_pred = [y_pred[i] for i, mask in enumerate(cluster_mask) if mask]
        
        if len(cluster_true) > 3:  # Need at least 4 guides for meaningful correlation
            try:
                gene_spearman = spearmanr(cluster_true, cluster_pred)[0]
                gene_performance['gene'].append(cluster)
                gene_performance['spearman_r'].append(gene_spearman)
                gene_performance['n_guides'].append(len(cluster_true))
            except:
                continue

gene_performance_df = pandas.DataFrame(gene_performance)
gene_performance_df.to_csv(f'{output_file_name}/gene_level_performance.csv', index=False)

# Plot gene-level performance distribution
if len(gene_performance_df) > 0:
    plt.figure(figsize=(10, 6))
    plt.hist(gene_performance_df['spearman_r'].dropna(), bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Per-Gene Spearman Correlation')
    plt.ylabel('Number of Genes')
    plt.title('Distribution of Gene-Level Prediction Performance')
    plt.axvline(gene_performance_df['spearman_r'].median(), color='red', 
                linestyle='--', label=f'Median: {gene_performance_df["spearman_r"].median():.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_file_name}/gene_level_performance_distribution.svg', dpi=400, bbox_inches='tight')
    plt.close()

# Model comparison with baseline
log_and_print("Comparing with baseline models...")
baseline_results = defaultdict(list)

# Simple baseline: predict median
for iteration, (train_gene_idx, test_gene_idx) in enumerate(gene_kf.split(unique_genes)):
    if iteration > 2:  # Just test on first 3 folds for speed
        break
        
    train_genes = unique_genes[train_gene_idx]
    test_genes = unique_genes[test_gene_idx]
    
    train_mask = X_df['clusters'].isin(train_genes) & X_df['dataset'].isin(training_sets)
    test_mask = X_df['clusters'].isin(test_genes)
    
    train_data = X_df[train_mask]
    test_data = X_df[test_mask]
    
    if len(train_data) == 0 or len(test_data) == 0:
        continue
    
    # Baseline 1: Overall median
    overall_median = train_data['log2FC'].median()
    y_test = test_data['log2FC'].values
    y_pred_median = np.full(len(y_test), overall_median)
    
    baseline_results['model'].append('Overall_Median')
    baseline_results['iteration'].append(iteration)
    baseline_results['r2'].append(r2_score(y_test, y_pred_median))
    baseline_results['spearman_r'].append(spearmanr(y_test, y_pred_median)[0])
    baseline_results['rmse'].append(np.sqrt(mean_squared_error(y_test, y_pred_median)))
    
    # Baseline 2: Gene-specific median
    gene_medians = train_data.groupby('clusters')['log2FC'].median().to_dict()
    overall_train_median = train_data['log2FC'].median()
    
    y_pred_gene_median = []
    for _, row in test_data.iterrows():
        gene_id = row['clusters']
        pred = gene_medians.get(gene_id, overall_train_median)
        y_pred_gene_median.append(pred)
    
    y_pred_gene_median = np.array(y_pred_gene_median)
    
    baseline_results['model'].append('Gene_Median')
    baseline_results['iteration'].append(iteration)
    baseline_results['r2'].append(r2_score(y_test, y_pred_gene_median))
    baseline_results['spearman_r'].append(spearmanr(y_test, y_pred_gene_median)[0])
    baseline_results['rmse'].append(np.sqrt(mean_squared_error(y_test, y_pred_gene_median)))

baseline_df = pandas.DataFrame(baseline_results)
baseline_df.to_csv(f'{output_file_name}/baseline_comparison.csv', index=False)

# Plot model comparison
if len(baseline_df) > 0 and len(performance_df) > 0:
    comparison_data = []
    
    # Add MERF results
    for _, row in performance_df.iterrows():
        comparison_data.append({'Model': 'MERF', 'R2': row['r2'], 'Spearman': row['spearman_r']})
    
    # Add baseline results
    baseline_summary = baseline_df.groupby('model').agg({
        'r2': 'mean',
        'spearman_r': 'mean'
    }).reset_index()
    
    for _, row in baseline_summary.iterrows():
        comparison_data.append({'Model': row['model'], 'R2': row['r2'], 'Spearman': row['spearman_r']})
    
    comparison_df = pandas.DataFrame(comparison_data)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.boxplot(data=comparison_df, x='Model', y='R2', ax=axes[0])
    axes[0].set_title('Model Comparison - R² Score')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(data=comparison_df, x='Model', y='Spearman', ax=axes[1])
    axes[1].set_title('Model Comparison - Spearman Correlation')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{output_file_name}/model_comparison.svg', dpi=400, bbox_inches='tight')
    plt.close()

# Final comprehensive report
log_and_print("\n=== FINAL COMPREHENSIVE REPORT ===")
log_and_print(f"Total processing time: {time.time() - start:.2f} seconds")
log_and_print(f"Output directory: {output_file_name}")
log_and_print(f"Enhanced validation: {'Enabled' if enhanced_validation else 'Disabled'}")

if len(performance_df) > 0:
    log_and_print(f"\nMEAN PERFORMANCE ACROSS {len(performance_df)} FOLDS:")
    log_and_print(f"R² Score: {performance_df['r2'].mean():.4f} ± {performance_df['r2'].std():.4f}")
    log_and_print(f"Spearman R: {performance_df['spearman_r'].mean():.4f} ± {performance_df['spearman_r'].std():.4f}")
    log_and_print(f"Pearson R: {performance_df['pearson_r'].mean():.4f} ± {performance_df['pearson_r'].std():.4f}")
    log_and_print(f"RMSE: {performance_df['rmse'].mean():.4f} ± {performance_df['rmse'].std():.4f}")

if len(gene_performance_df) > 0:
    log_and_print(f"\nGENE-LEVEL PERFORMANCE:")
    log_and_print(f"Genes analyzed: {len(gene_performance_df)}")
    log_and_print(f"Median gene-level Spearman R: {gene_performance_df['spearman_r'].median():.4f}")
    good_genes = len(gene_performance_df[gene_performance_df['spearman_r'] > 0.5])
    log_and_print(f"Genes with Spearman R > 0.5: {good_genes}/{len(gene_performance_df)} ({100*good_genes/len(gene_performance_df):.1f}%)")

# Save final iteration predictions
iteration_predictions_df.to_csv(f'{output_file_name}/enhanced_iteration_predictions.csv', index=False)

log_and_print(f"\nAll results saved to: {output_file_name}/")
log_and_print("Enhanced validation complete!")