import pandas
from merf import MERF
import sklearn.model_selection
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from scipy.stats import spearmanr, pearsonr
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
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
warnings.filterwarnings('ignore')

# Set matplotlib parameters
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif'] = 'Arial'
mpl.rcParams['font.size'] = 14
mpl.rcParams['legend.title_fontsize'] = 10
mpl.rcParams['legend.fontsize'] = 10
mpl.rcParams['xtick.labelsize'] = 12
mpl.rcParams['ytick.labelsize'] = 12
mpl.rcParams['figure.figsize'] = [5, 5]

import time
start = time.time()

import argparse
import sys

class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

# Initialize parser
parser = MyParser(usage='python %(prog)s datasets [options]', 
                 formatter_class=argparse.RawTextHelpFormatter,
                 description="""
This tool predicts CRISPR-Cas9 guide efficiency using Mixed Effects Random Forest (MERF).
Example: python CRISPR_Cas9_MERF.py -training 0,1,2
                  """)

# Add arguments
parser.add_argument("-training", type=str, default='0,1,2', 
                    help="""
Which datasets to use: 
    0: Dataset1 (e.g., Cui)
    1: Dataset2 (e.g., Rousset)
    2: Dataset3 (e.g., Wang )
    0,1: Dataset1 & Dataset2
    0,2: Dataset1 & Dataset3
    1,2: Dataset2 & Dataset3
    0,1,2: all 3 datasets
default: 0,1,2""")
parser.add_argument("-o", "--output", default="results", help="Output folder name. default: results")
parser.add_argument("-c", "--choice", default="", help="Simplified model options. -c CAI for CAI values, -c pasteur for Pasteur model features. default: None")
parser.add_argument("-s", "--split", default='gene', help="Train-test split strategy: gene/gene_dropdistance/guide_dropdistance. default: gene")
parser.add_argument("-F", "--feature_set", default='all', type=str, help="Feature set: all/pasteur. default: all")
parser.add_argument("-f", "--folds", type=int, default=10, help="Fold of cross validation. default: 10")
parser.add_argument("-t", "--test_size", type=float, default=0.2, help="Test size for splitting datasets. default: 0.2")
parser.add_argument("-r", "--random_seed", type=int, default=111, help="Random seed for reproducibility. default: 111")
parser.add_argument("-m", "--model", type=str, default='hyperopt', 
                    help="""
Model selection:
    autosklearn_rf: Optimized Random Forest from auto-sklearn
    hyperopt: Hyperparameter tuning using hyperopt
    default: hyperopt""")
parser.add_argument("-S", "--saved_cv_models", type=str, default=None, 
                   help="Folder with saved models for CV (MERF_model_N.sav) or full model (Merf_model.sav). default: None")

args = parser.parse_args()

# Process training sets
if args.training is not None:
    if ',' in args.training:
        training_sets = [int(i) for i in args.training.split(",")]
    else:
        training_sets = [int(args.training)]
else:
    training_sets = list(range(3))

# Set other parameters
split = args.split
feature_set = args.feature_set
folds = args.folds
test_size = args.test_size
random_seed = args.random_seed
model = args.model
saved_cv_models = args.saved_cv_models
output_file_name = args.output
choice = args.choice

# Create output directory
try:
    os.mkdir(output_file_name)
except FileExistsError:
    overwrite = input("Directory exists. Overwrite? (y/n): ")
    if overwrite.lower() == "y":
        os.system("rm -r %s" % output_file_name)
        os.mkdir(output_file_name)
    elif overwrite.lower() == "n":
        output_file_name = input("Enter new output directory name: ")
        os.mkdir(output_file_name)
    else:
        print("Invalid choice. Aborting.")
        sys.exit()

# Initialize logging
logging_file = output_file_name + '/log.txt'
open(logging_file, 'a').write(time.asctime() + "\n")
open(logging_file, 'a').write("Python script: %s\n" % sys.argv[0])
open(logging_file, 'a').write("Parsed arguments: %s\n\n" % args)

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(filename=logging_file, format='%(asctime)s - %(message)s', level=logging.INFO)

# Define CRISPR-Cas9 datasets
datasets = [
    '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E18_Cui.csv',
    '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/E75_Rousset.csv',
    '/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/Wang_dataset.csv'
]

labels = ['Cui', 'Rousset', 'Wang']
training_set_list = {
    tuple([0]): "Cui",
    tuple([1]): "Rousset", 
    tuple([2]): "Wang ",
    tuple([0,1]): "Cui & Rousset",
    tuple([0,2]): "Cui & Wang",
    tuple([1,2]): "Rousset & Wang",
    tuple([0,1,2]): "All 3 datasets"
}

# Sequence encoding functions
def self_encode(sequence):
    """One-hot encoding for guide sequences"""
    integer_encoded = np.zeros([len(sequence), 4], dtype=np.float64)
    nts = ['A', 'T', 'C', 'G']
    for i in range(len(sequence)):
        integer_encoded[i, nts.index(sequence[i])] = 1
    return integer_encoded.flatten()

def encode(seq):
    """Alternative encoding method"""
    return np.array([[int(b == p) for b in seq] for p in ["A", "T", "G", "C"]])

def find_target(df, before=20, after=20):
    """Extend target sequences from reference genome"""
    from Bio import SeqIO
    fasta_sequences = SeqIO.parse(open("/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/NC_000913.3.fasta"), 'fasta')    
    for fasta in fasta_sequences:
        reference_fasta = fasta.seq 
    
    extended_seq = []
    for i in df.index:
        if df["genome_pos_5_end"][i] > df["genome_pos_3_end"][i]:
            extended_seq.append(str(reference_fasta[df["genome_pos_3_end"][i]-1-after:df["genome_pos_5_end"][i]+before].reverse_complement()))
        else:
            extended_seq.append(str(reference_fasta[df["genome_pos_5_end"][i]-1-before:df["genome_pos_3_end"][i]+after]))
    return extended_seq

def encode_seqarr(seq, r):
    """One hot encoding of sequences for specific positions"""
    X = np.array([encode(''.join([s[i] for i in r])) for s in seq])
    return X.reshape(X.shape[0], -1)

def evaluate_model(y_true, y_pred, dataset_name=""):
    """Calculate and log multiple evaluation metrics"""
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
        'Spearman': spearmanr(y_true, y_pred)[0],
        'Pearson': pearsonr(y_true, y_pred)[0]
    }
    
    logging.info(f"\nModel Evaluation Metrics {dataset_name}:")
    for metric, value in metrics.items():
        logging.info(f"{metric}: {value:.4f}")
    
    return metrics

# Replace the DataFrame_input() function with this version:
def DataFrame_input(df):
    # Filter and clean data
    df = df.dropna(subset=['log2FC', 'geneid', 'sequence', 'PAM'])
    logging.info(f"Initial guides: {df.shape[0]}")
    
    # Calculate median log2FC per gene
    for dataset in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset]
        for gene in dataset_df['geneid'].unique():
            gene_df = dataset_df[dataset_df['geneid'] == gene]
            median = gene_df['log2FC'].median()
            df.loc[gene_df.index, 'median'] = median
            df.loc[gene_df.index, 'nr_guides'] = len(gene_df)
    
    # Filter genes with <5 guides
    df = df[df['nr_guides'] >= 5]
    
    # One-hot encode sequences
    def one_hot_encode_seq(seq):
        nts = ['A','T','C','G']
        return np.array([int(nt == s) for s in seq for nt in nts])
    
    seq_features = np.vstack(df['sequence'].apply(one_hot_encode_seq))
    pam_features = np.vstack(df['PAM'].apply(one_hot_encode_seq))
    
    # Prepare feature sets
    numeric_features = [
        'gene_GC_content', 'gene_length', 
        'distance_start_codon', 'distance_start_codon_perc',
        'MFE_hybrid_full', 'CRISPRoff_score'
    ]
    
    categorical_features = [
        f'dataset_{d}' for d in df['dataset'].unique() if d != 0
    ] + ['intercept']
    
    # Create feature matrices
    X_guide = np.hstack([
        df[numeric_features].values,
        seq_features,
        pam_features
    ])
    
    X_gene = df[categorical_features].copy()
    X_gene['intercept'] = 1
    
    # Prepare outputs
    y = df['log2FC'].values
    clusters = df['geneid'].values
    guideids = df.index.values
    
    feature_names = (
        numeric_features + 
        [f'seq_{i}_{nt}' for i in range(20) for nt in ['A','T','C','G']] +
        [f'pam_{i}_{nt}' for i in range(len(df['PAM'].iloc[0])) for nt in ['A','T','C','G']]
    )
    
    return X_gene, X_guide, y, categorical_features, feature_names, guideids, clusters

# Load and combine datasets
cui = pandas.read_csv(datasets[0], sep="\t")
# Convert only numeric columns to float
numeric_cols = ['log2FC', 'gene_length', 'gene_GC_content', 
               'distance_start_codon', 'distance_start_codon_perc',
               'MFE_hybrid_full', 'CRISPRoff_score']
cui[numeric_cols] = cui[numeric_cols].astype(float)
cui['dataset'] = [0] * cui.shape[0]
cui = cui.sample(frac=1, random_state=np.random.seed(111)).reset_index(drop=True)

rousset = pandas.read_csv(datasets[1], sep="\t")
# Convert only numeric columns to float
numeric_cols = ['log2FC', 'gene_length', 'gene_GC_content', 
               'distance_start_codon', 'distance_start_codon_perc',
               'MFE_hybrid_full', 'CRISPRoff_score']
rousset[numeric_cols] = rousset[numeric_cols].astype(float)
rousset['dataset'] = [1] * rousset.shape[0]
rousset = rousset.sample(frac=1, random_state=np.random.seed(111)).reset_index(drop=True)

wang = pandas.read_csv(datasets[2], sep="\t")
# Convert only numeric columns to float
numeric_cols = ['log2FC', 'gene_length', 'gene_GC_content', 
               'distance_start_codon', 'distance_start_codon_perc',
               'MFE_hybrid_full', 'CRISPRoff_score']
wang[numeric_cols] = wang[numeric_cols].astype(float)
wang['dataset'] = [2] * wang.shape[0]
wang = wang.sample(frac=1, random_state=np.random.seed(111)).reset_index(drop=True)

combined = pandas.concat([cui, rousset], ignore_index=True)
combined = pandas.concat([combined, wang], ignore_index=True)
combined = combined.sample(frac=1, random_state=np.random.seed(111)).reset_index(drop=True)

# Log dataset sizes
for i, dataset in enumerate(datasets):
    open(logging_file, 'a').write("Guides in %s: %d\n" % (labels[i], [cui, rousset, wang][i].shape[0]))
open(logging_file, 'a').write("Training on: %s\n" % training_set_list[tuple(training_sets)])

# Process input data
X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col = DataFrame_input(combined)
open(logging_file, 'a').write("Number of gene clusters: %d\n" % len(set(clusters)))
open(logging_file, 'a').write("Input processing time: %.2f s\n\n" % (time.time() - start))

# Create combined DataFrame
X_df = pandas.DataFrame(data=np.c_[X_gene, X_guide, y, clusters, guideids, medians, dataset_col],
                       columns=gene_features + guide_features + ['log2FC', 'clusters', 'guideid', 'median', 'dataset'])
X_df = X_df.loc[:, ~X_df.columns.duplicated()]

guideid_set = list(set(guideids))

# Set data types
# With this:
dtypes = {}
numeric_features = ['log2FC', 'gene_length', 'gene_GC_content', 
                   'distance_start_codon', 'distance_start_codon_perc',
                   'MFE_hybrid_full', 'CRISPRoff_score']  # Add all numeric columns here

for feature in X_df.columns.values:
    if feature in numeric_features:
        dtypes[feature] = float
    elif feature in ['genome_pos_5_end', 'genome_pos_3_end', 'geneid', 'dataset']:
        dtypes[feature] = int
    elif feature in ['sequence', 'sequence_30nt', 'PAM', 'genename']:
        dtypes[feature] = str  # Keep sequences as strings
    else:
        dtypes[feature] = object  # For mixed/categorical data

X_df = X_df.astype(dtypes)

# Separate numeric and categorical gene features
numeric_gene_features = [i for i in gene_features if 'dataset' not in i and i != 'intercept']
categorical_gene_feature = [i for i in gene_features if 'dataset' in i or i == 'intercept']

logging.info("Numeric gene features: %s" % numeric_gene_features)
logging.info("Categorical gene features: %s" % categorical_gene_feature)

# Initialize model
if model == 'autosklearn_rf':
    estimator = RandomForestRegressor(
        bootstrap=False, criterion='friedman_mse', max_depth=None,
        max_features=0.22442857329791677, max_leaf_nodes=None,
        min_impurity_decrease=0.0, min_samples_leaf=18,
        min_samples_split=16, min_weight_fraction_leaf=0.0,
        n_estimators=512, n_jobs=1, verbose=0, warm_start=False,
        random_state=np.random.seed(111)
    )

# Model training
training = True
if saved_cv_models is not None:
    try:
        # Load saved model
        filename = saved_cv_models + '/CRISPR_headers.sav'
        guide_features = pickle.load(open(filename, 'rb'))
        
        filename = saved_cv_models + '/Merf_model.sav'
        mrf_lgbm = pickle.load(open(filename, 'rb'))
        estimator = mrf_lgbm.trained_fe_model
        training = False
    except:
        training = True

if training:
    # Replace the hyperopt section with:
    if model == 'hyperopt':
        from hyperopt import hp, tpe, Trials, fmin, STATUS_OK
        
        space = {
            'n_estimators': hp.choice('n_estimators', range(50, 1000, 50)),
            'max_features': hp.uniform('max_features', 0.1, 0.9),
            'max_depth': hp.choice('max_depth', range(2, 30, 2)),
            'min_samples_split': hp.choice('min_samples_split', range(2, 20, 2)),
            'min_samples_leaf': hp.choice('min_samples_leaf', range(1, 20, 2)),
            'bootstrap': hp.choice('bootstrap', [True, False])
        }
        
        def objective(params):
            model = RandomForestRegressor(
                n_estimators=params['n_estimators'],
                max_features=params['max_features'],
                max_depth=params['max_depth'],
                min_samples_split=params['min_samples_split'],
                min_samples_leaf=params['min_samples_leaf'],
                bootstrap=params['bootstrap'],
                random_state=42,
                n_jobs=-1
            )
            
            mrf = MERF(model, max_iterations=10)
            mrf.fit(X_train, Z_train, clusters_train, y_train)
            
            score = -spearmanr(y_train, mrf.predict(X_train, Z_train, clusters_train))[0]
            return {'loss': score, 'status': STATUS_OK}
        
        trials = Trials()
        best = fmin(
            objective,
            space=space,
            algo=tpe.suggest,
            max_evals=100,
            trials=trials,
            rstate=np.random.RandomState(42)
        )
        
        # Save and log results
        idx = np.argmin(trials.losses())
        params = trials.trials[idx]["result"]["params"]
        
        with open(output_file_name + "/trials.hyperopt", "wb") as f:
            pickle.dump(trials, f)
        
        trail_results = defaultdict(list)
        for i in list(trials.trials):
            trail_results['loss'].append(i["result"]['loss'])
            for p in list(params.keys()):
                trail_results[p].append(i["result"]['params'][p])
        
        trail_results = pandas.DataFrame.from_dict(trail_results)
        trail_results.to_csv(output_file_name + '/trail_results.csv', sep='\t', index=False)
        
        estimator = RandomForestRegressor(
            criterion='friedman_mse',
            random_state=np.random.seed(111),
            **params
        )
        
        open(logging_file, 'a').write("Optimal hyperparameters: %s\n\n" % params)
    
    open(logging_file, 'a').write("Final estimator: %s\n\n" % estimator)
    
    # Create directory for saved models
    if not os.path.isdir(output_file_name + '/saved_model'):
        os.mkdir(output_file_name + '/saved_model')
    
    print(time.asctime(), 'Training final model...')
    
    # Prepare training data
    X_all = X_df[X_df['dataset'].isin(training_sets)][guide_features]
    guide_train, guide_val = sklearn.model_selection.train_test_split(
        guideid_set, test_size=test_size, random_state=np.random.seed(random_seed)
    )
    
    train = X_df[X_df['guideid'].isin(guide_train)]
    train = train[train['dataset'].isin(training_sets)]
    y_train = train['log2FC']
    X_train = train[guide_features]
    Z_train = train[gene_features]
    clusters_train = train['clusters']
    
    val = X_df[X_df['guideid'].isin(guide_val)]
    val = val[val['dataset'].isin(training_sets)]
    y_val = val['log2FC']
    X_val = val[guide_features]
    Z_val = val[gene_features]
    clusters_val = val['clusters']
    
    # Scale numeric features
    if len(numeric_gene_features) > 0:
        scaler = StandardScaler()
        Z_train = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                       np.array(Z_train[categorical_gene_feature])]
        Z_val = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                     np.array(Z_val[categorical_gene_feature])]
    
    # Special handling for Pasteur features
    if choice == 'pasteur':
        training_seq = find_target(train)
        training_seq = encode_seqarr(training_seq, list(range(34, 41)) + list(range(43, 59)))
        X_train = training_seq.reshape(training_seq.shape[0], -1)
        
        training_seq = find_target(val)
        training_seq = encode_seqarr(training_seq, list(range(34, 41)) + list(range(43, 59)))
        X_val = training_seq.reshape(training_seq.shape[0], -1)
    
    # Train final model
    if training:
        mrf_lgbm = MERF(estimator, max_iterations=15)
        mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train, X_val, Z_val, clusters_val, y_val)
    
    # Save model and components
    filename = output_file_name + '/saved_model/CRISPR_headers.sav'
    pickle.dump(guide_features, open(filename, 'wb'))
    
    filename = output_file_name + '/saved_model/Merf_model.sav'
    pickle.dump(mrf_lgbm, open(filename, 'wb'))
    
    filename = output_file_name + '/saved_model/CRISPR_model.sav'
    pickle.dump(mrf_lgbm.trained_fe_model, open(filename, 'wb'))
    
    # Save random effects coefficients
    coef = pandas.DataFrame(mrf_lgbm.trained_b, index=mrf_lgbm.trained_b.index)
    coef.columns = gene_features
    coef.to_csv(output_file_name + "/saved_model/random_coef.csv", sep='\t', index=True)
    
    # Calculate and save random effects
    train_re = train.groupby("clusters").mean()
    train_re = train_re.loc[coef.index]
    
    if len(numeric_gene_features) > 0:
        Z_train_re = np.c_[scaler.transform(train_re[numeric_gene_features]), 
                          np.array(train_re[categorical_gene_feature])]
    else:
        Z_train_re = np.array(train_re[categorical_gene_feature])
    
    effect = pandas.DataFrame(data=coef * Z_train_re, columns=gene_features)
    effect.to_csv(output_file_name + "/saved_model/random_effect.csv", sep='\t', index=True)
    
    open(logging_file, 'a').write("Model training time: %.2f s\n" % (time.time() - start))
    
    # Evaluate model performance
    train_pred = mrf_lgbm.predict(X_train, Z_train, clusters_train)
    val_pred = mrf_lgbm.predict(X_val, Z_val, clusters_val)
    
    train_metrics = evaluate_model(y_train, train_pred, "Training")
    val_metrics = evaluate_model(y_val, val_pred, "Validation")
    
    # Save metrics
    metrics_df = pandas.DataFrame({
        'Dataset': ['Training', 'Validation'],
        'RMSE': [train_metrics['RMSE'], val_metrics['RMSE']],
        'MAE': [train_metrics['MAE'], val_metrics['MAE']],
        'R2': [train_metrics['R2'], val_metrics['R2']],
        'Spearman': [train_metrics['Spearman'], val_metrics['Spearman']],
        'Pearson': [train_metrics['Pearson'], val_metrics['Pearson']]
    })
    
    metrics_df.to_csv(output_file_name + '/model_metrics.csv', index=False)
    
    # Plot performance metrics
    plt.figure(figsize=(10, 6))
    sns.barplot(data=metrics_df.melt(id_vars='Dataset'), x='variable', y='value', hue='Dataset')
    plt.title('Model Performance Metrics')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_file_name + '/performance_metrics.png', dpi=300)
    plt.close()
    
    # Plot random effect coefficients
    plot_data = defaultdict(list)
    for i in coef.index:
        for feature in gene_features:
            plot_data['value'].append(coef[feature][i])
            plot_data['feature'].append(feature)
    
    plt.figure()
    sns.boxplot(data=plot_data, x='value', y='feature', orient='h', showfliers=False, palette='Blues')
    plt.xlabel("Coefficient")
    plt.xticks(fontsize='small')
    plt.subplots_adjust(left=0.35)
    plt.savefig(output_file_name + '/Coef_random_effect_model.svg', dpi=400)
    plt.close()
    
    # Plot feature effects
    plot_data = defaultdict(list)
    for i in effect.index:
        for feature in gene_features:
            plot_data['value'].append(effect[feature][i])
            plot_data['feature'].append(feature)
    
    plt.figure()
    sns.boxplot(data=plot_data, x='value', y='feature', orient='h', showfliers=False, palette='Blues')
    plt.xlabel("Feature effects")
    plt.xticks(fontsize='small')
    plt.subplots_adjust(left=0.35)
    plt.savefig(output_file_name + '/feature_effects_random_effect_model.svg', dpi=400)
    plt.close()
    
    # Plot MERF predictions vs actual
    train['pred'] = mrf_lgbm.predict(X_train, Z_train, clusters_train)
    
    plt.figure()
    for data in training_sets:
        train_dataset = train[train['dataset'] == data]
        ax = sns.scatterplot(
            x=train_dataset['log2FC'], 
            y=train_dataset['pred'], 
            label=labels[data], 
            alpha=0.5, 
            edgecolor='white'
        )
        plt.text(
            0.65, 0.10 - data * 0.05,
            f"{labels[data]} Spearman R: {spearmanr(train_dataset['log2FC'], train_dataset['pred'])[0]:.3f}",
            transform=ax.transAxes, fontsize='x-small'
        )
    
    plt.legend()
    plt.xlabel("Measured logFC")
    plt.ylabel("Predictions")
    plt.savefig(output_file_name + "/merf.svg", dpi=400)
    plt.close()
    
    # Plot random effects vs gene medians
    plt.figure()
    for data in training_sets:
        median_dataset = train[train['dataset'] == data]
        median_dataset = median_dataset.groupby('clusters').mean()
        
        ax = sns.scatterplot(
            x=median_dataset['median'], 
            y=median_dataset['gene_pred'], 
            label=labels[data], 
            alpha=0.5, 
            edgecolor='white'
        )
        
        plt.text(
            0.55, 0.15 - data * 0.05,
            f"{labels[data]} Spearman R: {spearmanr(median_dataset['median'], median_dataset['gene_pred'])[0]:.3f}",
            transform=ax.transAxes, fontsize='small'
        )
    
    plt.legend()
    plt.xlabel("Median logFC of gRNAs for each gene", fontsize=14)
    plt.ylabel("Predicted Random effects", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title('Train')
    plt.savefig(output_file_name + "/random_median_train.svg", dpi=400)
    plt.close()
    
    # Plot fixed effects vs residuals
    plt.figure()
    for data in training_sets:
        train_dataset = train[train['dataset'] == data]
        X_dataset = train_dataset[guide_features]
        
        ax = sns.scatterplot(
            x=train_dataset['log2FC'] - train_dataset['gene_pred'], 
            y=mrf_lgbm.trained_fe_model.predict(X_dataset), 
            label=labels[data], 
            alpha=0.5
        )
        
        plt.text(
            0.55, 0.15 - data * 0.05,
            f"{labels[data]} Spearman R: {spearmanr(train_dataset['log2FC'] - train_dataset['gene_pred'],  mrf_lgbm.trained_fe_model.predict(X_dataset))[0]:.3f}",transform=ax.transAxes, fontsize='small'
        )
    
    plt.legend()
    plt.xlabel("Residual of logFC")
    plt.ylabel("Predicted Fixed effects")
    plt.title('Train')
    plt.savefig(output_file_name + "/fixed_train.svg", dpi=400)
    plt.close()
    
    # SHAP analysis for feature importance
    print(time.asctime(), 'Calculating SHAP values...')
    import shap
    
    tree_explainer = shap.TreeExplainer(mrf_lgbm.trained_fe_model)
    shap_values = tree_explainer.shap_values(X_all, check_additivity=False)
    
    # Save SHAP values
    values = pandas.DataFrame({
        'shap_values': np.mean(np.absolute(shap_values), axis=0),
        'features': guide_features
    })
    values.to_csv(output_file_name + "/shap_value_mean.csv", index=False, sep='\t')
    
    open(logging_file, 'a').write("SHAP calculation time: %.2f s\n" % (time.time() - start))
    
    # SHAP summary plots
    shap.summary_plot(shap_values, X_all, plot_type="bar", show=False, color_bar=True, max_display=10)
    plt.subplots_adjust(left=0.35, top=0.95)
    plt.savefig(output_file_name + "/shap_value_bar.svg", dpi=400)
    plt.close()
    
    for i in [10, 15, 30]:
        shap.summary_plot(shap_values, X_all, show=False, max_display=i, alpha=0.05)
        plt.subplots_adjust(left=0.4, top=0.95, bottom=0.1)
        plt.yticks(fontsize='medium')
        plt.xticks(fontsize='medium')
        plt.savefig(output_file_name + f"/shap_value_top{i}.svg", dpi=400)
        plt.close()
    
    # SHAP dependence plots for important features
    if "distance_start_codon_perc" in X_all.columns:
        fig, ax = plt.subplots(figsize=(6, 6))
        shap.dependence_plot(
            "distance_start_codon_perc", shap_values, X_all,
            feature_names=X_all.columns.values.tolist(), show=False,
            interaction_index="distance_start_codon", ax=ax, alpha=0.2
        )
        plt.gcf().axes[-1].set_aspect('auto')
        plt.gcf().axes[-1].set_box_aspect(30)
        plt.savefig(output_file_name + "/distance_start_codon_perc.svg", dpi=400)
        plt.close()
    
    if "distance_start_codon" in X_all.columns:
        fig, ax = plt.subplots(figsize=(6, 6))
        shap.dependence_plot(
            "distance_start_codon", shap_values, X_all,
            feature_names=X_all.columns.values.tolist(), show=False,
            interaction_index="distance_start_codon_perc", ax=ax, alpha=0.2
        )
        plt.savefig(output_file_name + "/distance_start_codon.svg", dpi=400)
        plt.close()

# Cross-validation
print(time.asctime(), 'Starting 10-fold CV...')
iteration_predictions = defaultdict(list)
kf = sklearn.model_selection.KFold(n_splits=folds, shuffle=True, random_state=np.random.seed(random_seed))
iteration = 0

if not os.path.isdir(output_file_name + '/saved_model'):
    os.mkdir(output_file_name + '/saved_model')

for train_index, test_index in kf.split(guideid_set):
    guide_train = np.array(guideid_set)[train_index]
    test_index = np.array(guideid_set)[test_index]
    
    training = True
    if saved_cv_models is not None:
        filename = saved_cv_models + f'/MERF_model_{iteration}.sav'
        if os.path.isfile(filename):
            mrf_lgbm = pickle.load(open(filename, 'rb'))
            training = False
            estimator = mrf_lgbm.trained_fe_model
        else:
            print('Saved model not found. Training new model.')
            training = True
    
    if training and model == 'hyperopt':
        from hyperopt import hp, tpe, Trials, fmin, STATUS_OK
        from hyperopt.early_stop import no_progress_loss
        import hyperopt
        
        space = {
            'bootstrap': hp.choice('bootstrap', [True, False]),
            'n_estimators': hp.choice('n_estimators', np.arange(50, 1000, 10)),
            'max_features': hp.uniform('max_features', 0.0, 1.0),
            'max_depth': hp.quniform('max_depth', 2, 30, 1),
            'min_samples_leaf': hp.choice('min_samples_leaf', np.arange(1, 20, 1)),
            'min_samples_split': hp.choice('min_samples_split', np.arange(2, 20, 1))
        }
        
        def objective_sklearn(params):
            int_types = ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']
            params = convert_int_params(int_types, params)
            
            estimator = RandomForestRegressor(
                criterion='friedman_mse',
                random_state=np.random.seed(111),
                **params
            )
            
            inner_kf = sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=np.random.seed(111))
            scores = []
            
            for train_inner, test_inner in inner_kf.split(train_index):
                train_inner = np.array(guideid_set)[train_inner]
                test_inner = np.array(guideid_set)[test_inner]
                
                train_inner, val_inner = sklearn.model_selection.train_test_split(
                    train_inner, test_size=test_size, random_state=np.random.seed(111)
                )
                
                train = X_df[X_df['guideid'].isin(train_inner)]
                train = train[train['dataset'].isin(training_sets)]
                y_train = train['log2FC']
                X_train = train[guide_features]
                Z_train = train[gene_features]
                clusters_train = train['clusters']
                
                val = X_df[X_df['guideid'].isin(val_inner)]
                val = val[val['dataset'].isin(training_sets)]
                y_val = val['log2FC']
                X_val = val[guide_features]
                Z_val = val[gene_features]
                clusters_val = val['clusters']
                
                if len(numeric_gene_features) > 0:
                    scaler = StandardScaler()
                    Z_train = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                                   np.array(Z_train[categorical_gene_feature])]
                    Z_val = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                                 np.array(Z_val[categorical_gene_feature])]
                
                test = X_df[X_df['guideid'].isin(test_inner)]
                y_test = test['log2FC']
                X_test = test[guide_features]
                clusters_test = test['clusters']
                
                mrf_lgbm = MERF(estimator, max_iterations=10)
                mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train, X_val, Z_val, clusters_val, y_val)
                
                d = defaultdict(list)
                d['log2FC'] += list(y_test)
                d['pred'] += list(mrf_lgbm.trained_fe_model.predict(X_test))
                d['clusters'] += list(clusters_test)
                d['dataset'] += list(test['dataset'])
                
                D = pandas.DataFrame.from_dict(d)
                
                for k in range(3):
                    D_dataset = D[D['dataset'] == k]
                    for j in set(D_dataset['clusters']):
                        D_gene = D_dataset[D_dataset['clusters'] == j]
                        sr, _ = spearmanr(D_gene['log2FC'], D_gene['pred'])
                        scores.append(-sr)
            
            score = np.median(scores)
            return {'loss': score, 'params': params, 'status': STATUS_OK}
        
        n_trials = 100
        trials = Trials()
        best = fmin(
            fn=objective_sklearn,
            space=space,
            algo=tpe.suggest,
            max_evals=n_trials,
            trials=trials,
            early_stop_fn=no_progress_loss(5),
            rstate=np.random.default_rng(111)
        )
        
        idx = np.argmin(trials.losses())
        params = trials.trials[idx]["result"]["params"]
        
        with open(output_file_name + f"/trials_{iteration}.hyperopt", "wb") as f:
            pickle.dump(trials, f)
        
        trail_results = defaultdict(list)
        for i in list(trials.trials):
            trail_results['loss'].append(i["result"]['loss'])
            for p in list(params.keys()):
                trail_results[p].append(i["result"]['params'][p])
        
        trail_results = pandas.DataFrame.from_dict(trail_results)
        trail_results.to_csv(output_file_name + f'/trail_results_{iteration}.csv', sep='\t', index=False)
        
        estimator = RandomForestRegressor(
            criterion='friedman_mse',
            random_state=np.random.seed(111),
            **params
        )
        
        open(logging_file, 'a').write(f"Fold {iteration}: Optimal hyperparameters: {params}\n")
    
    if training:
        guide_train, guide_val = sklearn.model_selection.train_test_split(
            guide_train, test_size=test_size, random_state=np.random.seed(random_seed)
        )
        
        train = X_df[X_df['guideid'].isin(guide_train)]
        train = train[train['dataset'].isin(training_sets)]
        y_train = train['log2FC']
        X_train = train[guide_features]
        Z_train = train[gene_features]
        clusters_train = train['clusters']
        
        val = X_df[X_df['guideid'].isin(guide_val)]
        val = val[val['dataset'].isin(training_sets)]
        y_val = val['log2FC']
        X_val = val[guide_features]
        Z_val = val[gene_features]
        clusters_val = val['clusters']
        
        if len(numeric_gene_features) > 0:
            scaler = StandardScaler()
            Z_train = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                           np.array(Z_train[categorical_gene_feature])]
            Z_val = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                         np.array(Z_val[categorical_gene_feature])]
        
        mrf_lgbm = MERF(estimator, max_iterations=15)
        mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train, X_val, Z_val, clusters_val, y_val)
        
        filename = output_file_name + f'/saved_model/MERF_model_{iteration}.sav'
        pickle.dump(mrf_lgbm, open(filename, 'wb'))
    
    # Test set predictions
    test = X_df[X_df['guideid'].isin(test_index)]
    y_test = test['log2FC']
    X_test = test[guide_features]
    Z_test = test[gene_features]
    clusters_test = test['clusters']
    
    iteration += 1
    iteration_predictions['log2FC'].append(list(y_test))
    iteration_predictions['pred'].append(list(mrf_lgbm.trained_fe_model.predict(X_test)))
    iteration_predictions['iteration'].append(iteration)
    iteration_predictions['dataset'].append(list(test['dataset']))
    iteration_predictions['clusters'].append(list(test['clusters']))

# Save CV predictions
iteration_predictions = pandas.DataFrame.from_dict(iteration_predictions)
iteration_predictions.to_csv(output_file_name + '/iteration_predictions.csv', sep='\t', index=False)

open(logging_file, 'a').write("\n10-fold CV completed in %.2f s\n\n" % (time.time() - start))

# Calculate and log CV performance
open(logging_file, 'a').write("Median Spearman correlation per gene:\n")

df = iteration_predictions.copy()
plot_data = defaultdict(list)

for i in list(df.index):
    d = defaultdict(list)
    d['log2FC'] += list(df['log2FC'][i])
    d['pred'] += list(df['pred'][i])
    d['clusters'] += list(df['clusters'][i])
    d['dataset'] += list(df['dataset'][i])
    
    D = pandas.DataFrame.from_dict(d)
    
    for k in range(3):
        D_dataset = D[D['dataset'] == k]
        for j in set(D_dataset['clusters']):
            D_gene = D_dataset[D_dataset['clusters'] == j]
            sr, _ = spearmanr(D_gene['log2FC'], D_gene['pred'])
            plot_data['sr'].append(sr)
            plot_data['dataset'].append(k)

plot_data = pandas.DataFrame.from_dict(plot_data)

for k in range(3):
    p = plot_data[plot_data['dataset'] == k]
    open(logging_file, 'a').write(
        "%s (median/mean): %.3f / %.3f\n" % 
        (labels[k], np.nanmedian(p['sr']), np.nanmean(p['sr']))
    )

open(logging_file, 'a').write(
    "All datasets (median/mean): %.3f / %.3f\n\n" % 
    (np.nanmedian(plot_data['sr']), np.nanmean(plot_data['sr']))
)

# Final execution time
print(time.asctime(), 'Done.')
open(logging_file, 'a').write("Total execution time: %.2f seconds\n" % (time.time() - start))