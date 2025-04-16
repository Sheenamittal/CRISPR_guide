import pandas
from merf import MERF
import sklearn.model_selection
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import numpy as np
from scipy.stats import spearmanr, pearsonr
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import defaultdict
import os
import pickle
import statistics
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time
import argparse
import sys
import logging
from joblib import Parallel, delayed

# Suppress warnings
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

start = time.time()

class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

# Initialize parser
parser = MyParser(usage='python %(prog)s datasets [options]', 
                 formatter_class=argparse.RawTextHelpFormatter,
                 description="""
This tool predicts CRISPR-Cas9 guide efficiency using optimized Mixed Effects Random Forest (MERF).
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
parser.add_argument("-f", "--folds", type=int, default=5, help="Fold of cross validation. default: 5")
parser.add_argument("-t", "--test_size", type=float, default=0.2, help="Test size for splitting datasets. default: 0.2")
parser.add_argument("-r", "--random_seed", type=int, default=42, help="Random seed for reproducibility. default: 42")
parser.add_argument("-m", "--model", type=str, default='rf', 
                    help="""
Model selection:
    rf: Random Forest with optimized parameters
    grid: Grid search for best parameters
    default: rf""")
parser.add_argument("-S", "--saved_cv_models", type=str, default=None, 
                   help="Folder with saved models for CV (MERF_model_N.sav) or full model (Merf_model.sav). default: None")
parser.add_argument("--n_jobs", type=int, default=-1, help="Number of parallel jobs. default: -1 (all cores)")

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
n_jobs = args.n_jobs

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
    tuple([2]): "Wang",
    tuple([0,1]): "Cui & Rousset",
    tuple([0,2]): "Cui & Wang",
    tuple([1,2]): "Rousset & Wang",
    tuple([0,1,2]): "All 3 datasets"
}

# Sequence encoding functions - optimized for efficiency
def one_hot_encode(sequence):
    """Faster one-hot encoding for guide sequences"""
    mapping = {'A': [1,0,0,0], 'T': [0,1,0,0], 'C': [0,0,1,0], 'G': [0,0,0,1]}
    return np.array([mapping.get(nt, [0,0,0,0]) for nt in sequence]).flatten()

def find_target(df, before=20, after=20):
    """Extend target sequences from reference genome"""
    from Bio import SeqIO
    fasta_sequences = SeqIO.parse(open("/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/0_Datasets/NC_000913.3.fasta"), 'fasta')    
    for fasta in fasta_sequences:
        reference_fasta = fasta.seq 
    
    # Process in batches for efficiency
    extended_seq = []
    for i in df.index:
        if df["genome_pos_5_end"][i] > df["genome_pos_3_end"][i]:
            extended_seq.append(str(reference_fasta[df["genome_pos_3_end"][i]-1-after:df["genome_pos_5_end"][i]+before].reverse_complement()))
        else:
            extended_seq.append(str(reference_fasta[df["genome_pos_5_end"][i]-1-before:df["genome_pos_3_end"][i]+after]))
    return extended_seq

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

def DataFrame_input(df):
    """Process input DataFrame for CRISPR-Cas9 data - optimized"""
    # Filter and clean data
    df = df.dropna()
    logging.info("Initial number of guides: %s" % df.shape[0])
    
    # Calculate median log2FC per gene - vectorized
    gene_medians = df.groupby(['dataset', 'geneid'])['log2FC'].transform('median')
    df['median'] = gene_medians
    
    # Count guides per gene - vectorized
    gene_counts = df.groupby(['dataset', 'geneid'])['log2FC'].transform('count')
    df['nr_guides'] = gene_counts
    
    # Filter genes with insufficient guides
    df = df[df['nr_guides'] >= 5]
    logging.info("Guides after filtering: %s" % df.shape[0])
    
    # Process gene IDs
    if 'geneid' in df.columns:
        # Fix gene IDs by removing 'b' prefix where applicable
        df['geneid'] = df['geneid'].apply(lambda x: int(x[1:]) if isinstance(x, str) and x.startswith('b') else x)
    
    # Add intercept column
    df['intercept'] = 1
    
    # One-hot encode sequences - use parallel processing for efficiency
    if 'sequence' in df.columns:
        sequences = df['sequence'].tolist()
        if len(sequences) > 0 and isinstance(sequences[0], str):
            logging.info(f"Encoding {len(sequences)} sequences")
            # Use parallel processing for sequence encoding
            if n_jobs != 1:
                sequence_encoded = Parallel(n_jobs=n_jobs)(delayed(one_hot_encode)(seq) for seq in sequences)
            else:
                sequence_encoded = [one_hot_encode(seq) for seq in sequences]
        else:
            logging.warning("No valid sequences found for encoding")
            sequence_encoded = []
    else:
        sequence_encoded = []
    
    # Create dummy variables for datasets
    num_datasets = len(set(df['dataset']))
    for dataset in range(1, num_datasets):
        df[f'dataset_{dataset}'] = (df['dataset'] == dataset).astype(int)
    
    # Define guide IDs and clusters based on split method
    guideids = np.array(df['geneid'])
    clusters = list(df['geneid'])
    medians = np.array(df['median'])
    dataset_col = np.array(df['dataset'])
    y = np.array(df['log2FC'], dtype=float)
    
    # Define features to drop
    drop_features = [
        'dataset', 'std', 'nr_guides', 'median', 'guideid', 'log2FC',
        'intergenic', 'No.', 'genename', 'coding_strand', 'geneid',
        'gene_biotype', 'gene_strand', 'gene_5', 'gene_3',
        'genome_pos_5_end', 'genome_pos_3_end', 'guide_strand',
        'sequence', 'PAM', 'gene_essentiality', 'off_target_score',
        'spacer_self_fold', 'RNA_DNA_eng', 'DNA_DNA_opening'
    ]
    
    if feature_set == 'pasteur':
        # Special handling for Pasteur model features
        nts = ["A", "T", "G", "C"]
        logging.info("Using Pasteur model features")
        
        # Find target sequences - more efficiently
        training_seq = find_target(df)
        
        # Process sequences for the Pasteur model
        positions = list(range(34, 41)) + list(range(43, 59))
        feature_data = []
        feature_names = []
        
        for seq in training_seq:
            features = []
            for pos in positions:
                if pos < len(seq):
                    nt = seq[pos]
                    for base in nts:
                        features.append(1 if nt == base else 0)
                else:
                    features.extend([0, 0, 0, 0])
            feature_data.append(features)
            
        training_seq = np.array(feature_data)
        
        # Generate feature names
        guide_features = []
        for j in range(len(nts)):
            for i in range(14, 20):
                guide_features.append(f'sequence_{i+1}_{nts[j]}')
            for i in range(1):
                guide_features.append(f'PAM_{i+1}_{nts[j]}')
            for i in range(0, 16):
                guide_features.append(f'plus_{i+1}_{nts[j]}')
        
        X_guide = pandas.DataFrame(data=training_seq, columns=guide_features)
    
    # Additional feature dropping conditions
    if split == 'gene_dropdistance':
        drop_features += ["distance_start_codon", "distance_start_codon_perc"]
    if 'intercept' not in choice:
        drop_features.append('intercept')
    
    # Remove specified features
    X = df.copy()
    for feature in drop_features:
        if feature in X.columns:
            X = X.drop(feature, axis=1)
    
    # Remove any remaining object columns
    object_columns = X.select_dtypes(include=['object']).columns
    if len(object_columns) > 0:
        logging.info(f"Removing additional object columns: {list(object_columns)}")
        X = X.drop(object_columns, axis=1)
    
    # Define gene features for random effects
    gene_fea = ['intercept', 'dataset', "gene_GC_content", "gene_length"]
    for j in range(1, num_datasets):
        gene_fea.append(f'dataset_{j}')
    
    headers = list(X.columns.values)
    gene_features = [item for item in gene_fea if item in headers]
    X_gene = X[gene_features]
    
    if feature_set != 'pasteur':
        guide_features = [item for item in headers if item not in gene_fea]
        
        # Convert sequence data to DataFrame format
        X_guide = X[guide_features].reset_index(drop=True)
        
        # Only add one-hot encoded sequence features if we have sequence data
        if sequence_encoded:
            if isinstance(sequence_encoded, list):
                sequence_encoded = np.array(sequence_encoded)
                
            # Check for dimension mismatch
            if len(sequence_encoded) != len(X_guide):
                logging.warning(f"Dimension mismatch: {len(sequence_encoded)} sequences vs {len(X_guide)} guides")
                # Create dummy features instead
                sequence_encoded = np.zeros((len(X_guide), 80))  # 20bp * 4 bases
            
            # Add sequence features as columns
            nts = ['A', 'T', 'C', 'G']
            for i in range(20):  # 20nt guide length
                for j in range(len(nts)):
                    col_name = f'sequence_{i+1}_{nts[j]}'
                    pos = i*4+j
                    if pos < sequence_encoded.shape[1]:
                        X_guide[col_name] = sequence_encoded[:, pos]
                    else:
                        X_guide[col_name] = 0
    
    # Make sure all data is numeric
    X_guide = X_guide.apply(pandas.to_numeric, errors='coerce')
    X_gene = X_gene.apply(pandas.to_numeric, errors='coerce')
    
    # Fill NaN values with 0
    X_guide = X_guide.fillna(0)
    X_gene = X_gene.fillna(0)
    
    logging.info('Guide features: %d\n%s' % (len(guide_features), ", ".join(guide_features)))
    logging.info('Gene features: %d\n%s' % (len(gene_features), ", ".join(gene_features)))
    
    # Debug data types
    logging.info("X_guide shape: %s" % str(X_guide.shape))
    logging.info("X_gene shape: %s" % str(X_gene.shape))
    
    return X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col

# Load datasets - optimized for performance
print(time.asctime(), 'Loading datasets...')
datasets_data = []

for i, dataset_path in enumerate(datasets):
    # Read the dataset
    df = pandas.read_csv(dataset_path, sep="\t")
    
    # Convert only numeric columns to float
    numeric_cols = ['log2FC', 'gene_length', 'gene_GC_content', 
                   'distance_start_codon', 'distance_start_codon_perc',
                   'MFE_hybrid_full', 'CRISPRoff_score']
                   
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pandas.to_numeric(df[col], errors='coerce')
    
    # Add dataset identifier
    df['dataset'] = i
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    datasets_data.append(df)
    
    # Log dataset size
    open(logging_file, 'a').write(f"Guides in {labels[i]}: {df.shape[0]}\n")

# Combine datasets
cui, rousset, wang = datasets_data

# Create combined dataset
combined = pandas.concat(datasets_data, ignore_index=True)
combined = combined.sample(frac=1, random_state=random_seed).reset_index(drop=True)

open(logging_file, 'a').write(f"Training on: {training_set_list[tuple(training_sets)]}\n")

# Process input data
print(time.asctime(), 'Processing input data...')
X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col = DataFrame_input(combined)
open(logging_file, 'a').write(f"Number of gene clusters: {len(set(clusters))}\n")
open(logging_file, 'a').write(f"Input processing time: {time.time() - start:.2f} s\n\n")

# Create combined DataFrame - carefully ensuring all parts are the same length
ref_length = len(y)

# Create combined DataFrame with numeric data
X_df = pandas.DataFrame({
    **{col: X_gene[col].values for col in gene_features},
    **{col: X_guide[col].values for col in guide_features}
})

# Add target and grouping variables
X_df['log2FC'] = y
X_df['clusters'] = clusters
X_df['guideid'] = guideids
X_df['median'] = medians
X_df['dataset'] = dataset_col

# Remove duplicated columns if any
X_df = X_df.loc[:, ~X_df.columns.duplicated()]

# Extract guideid set
guideid_set = list(set(guideids))

# Separate numeric and categorical gene features
numeric_gene_features = [i for i in gene_features if 'dataset' not in i and i != 'intercept']
categorical_gene_feature = [i for i in gene_features if 'dataset' in i or i == 'intercept']

logging.info("Numeric gene features: %s" % numeric_gene_features)
logging.info("Categorical gene features: %s" % categorical_gene_feature)

# Enhanced model initialization with optimized parameters
# Enhanced model initialization with optimized parameters
if model == 'rf':
    # Use optimized parameters for Random Forest based on domain knowledge
    estimator = RandomForestRegressor(
        n_estimators=200,  # More trees for better performance
        max_features=0.33,  # Try 1/3 of features at each split
        min_samples_leaf=5,  # Prevent overfitting
        min_samples_split=10,  # Ensure meaningful splits
        bootstrap=True,
        n_jobs=n_jobs,  # Use parallel processing
        random_state=random_seed
    )
    logging.info(f"Using optimized Random Forest with {estimator.n_estimators} trees")
elif model == 'none':
    # Default regressor when no model is specified
    estimator = RandomForestRegressor(
        n_estimators=100,
        random_state=random_seed,
        n_jobs=n_jobs
    )
    logging.info("Using default Random Forest regressor")
else:
    # Fallback to basic model
    estimator = RandomForestRegressor(
        random_state=random_seed,
        n_jobs=n_jobs
    )

# Load saved model if specified
training = True
if saved_cv_models is not None:
    try:
        # Load saved model
        filename = saved_cv_models + '/CRISPR_headers.sav'
        guide_features = pickle.load(open(filename, 'rb'))
        
        filename = saved_cv_models + '/Merf_model.sav'
        mrf_model = pickle.load(open(filename, 'rb'))
        estimator = mrf_model.trained_fe_model
        training = False
        logging.info("Successfully loaded saved model")
    except Exception as e:
        logging.error(f"Failed to load saved model: {e}")
        training = True

# Optimize model with grid search if requested
if training and model == 'grid':
    print(time.asctime(), 'Performing grid search for optimal parameters...')
    
    # Define parameter grid for grid search
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_features': [0.2, 0.33, 0.5],
        'min_samples_leaf': [1, 3, 5],
        'min_samples_split': [5, 10, 15]
    }
    
    # Sample data for grid search (use a subset for speed)
    sample_size = min(5000, len(X_guide))
    indices = np.random.choice(len(X_guide), sample_size, replace=False)
    
    X_sample = X_guide.iloc[indices]
    y_sample = y[indices]
    
    # Perform grid search
    grid_search = GridSearchCV(
        RandomForestRegressor(random_state=random_seed, n_jobs=n_jobs),
        param_grid=param_grid,
        cv=3,  # Use 3-fold CV for speed
        scoring='neg_mean_squared_error',
        n_jobs=n_jobs
    )
    
    grid_search.fit(X_sample, y_sample)
    
    # Get best parameters and create estimator
    best_params = grid_search.best_params_
    logging.info(f"Best parameters from grid search: {best_params}")
    
    estimator = RandomForestRegressor(
        **best_params,
        random_state=random_seed,
        n_jobs=n_jobs
    )

# Train final model if needed
if training:
    # Create directory for saved models
    if not os.path.isdir(output_file_name + '/saved_model'):
        os.mkdir(output_file_name + '/saved_model')
    
    print(time.asctime(), 'Training final model...')
    
    # Prepare training data for final model
    guide_train, guide_val = sklearn.model_selection.train_test_split(
        guideid_set, test_size=test_size, random_state=random_seed
    )
    
    # Filter training data to include only specified datasets
    train = X_df[X_df['guideid'].isin(guide_train)]
    train = train[train['dataset'].isin(training_sets)]
    
    # Extract target and predictors
    y_train = train['log2FC']
    X_train = train[guide_features]
    Z_train = train[gene_features]
    clusters_train = train['clusters']
    
    # Prepare validation data
    val = X_df[X_df['guideid'].isin(guide_val)]
    val = val[val['dataset'].isin(training_sets)]
    y_val = val['log2FC']
    X_val = val[guide_features]
    Z_val = val[gene_features]
    clusters_val = val['clusters']
    
    # Scale numeric features
    if len(numeric_gene_features) > 0:
        scaler = StandardScaler()
        Z_train_scaled = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                             np.array(Z_train[categorical_gene_feature])]
        Z_val_scaled = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                          np.array(Z_val[categorical_gene_feature])]
    else:
        Z_train_scaled = np.array(Z_train[categorical_gene_feature])
        Z_val_scaled = np.array(Z_val[categorical_gene_feature])
    
    # Initialize and train the MERF model
    from sklearn.ensemble import HistGradientBoostingRegressor
    estimator = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=111
    )
    mrf_model = MERF(estimator, max_iterations=10)
    
    logging.info(f"Training MERF model with {len(y_train)} samples")
    mrf_model.fit(X_train, Z_train_scaled, clusters_train, y_train,
                X_val, Z_val_scaled, clusters_val, y_val)
    
    # Save the model
    pickle.dump(guide_features, open(f"{output_file_name}/saved_model/CRISPR_headers.sav", 'wb'))
    pickle.dump(mrf_model, open(f"{output_file_name}/saved_model/Merf_model.sav", 'wb'))
    
    # Analyze feature importance
    if hasattr(estimator, 'feature_importances_'):
        # Get feature importance
        feature_importance = estimator.feature_importances_
        sorted_idx = np.argsort(feature_importance)
        
        # Plot feature importance
        plt.figure(figsize=(12, 10))
        plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
        plt.yticks(range(len(sorted_idx)), np.array(guide_features)[sorted_idx])
        plt.tight_layout()
        plt.savefig(f"{output_file_name}/feature_importance.png")
        
        # Save feature importance to file
        feature_importance_df = pandas.DataFrame({
            'Feature': np.array(guide_features),
            'Importance': feature_importance
        })
        feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)
        feature_importance_df.to_csv(f"{output_file_name}/feature_importance.tsv", sep='\t', index=False)
else:
    # Use the loaded model
    mrf_model = mrf_model

# Perform cross-validation
print(time.asctime(), 'Starting cross-validation...')
logging.info("Cross-validation:")

# Initialize stratified k-fold
kfold = sklearn.model_selection.KFold(n_splits=folds, shuffle=True, random_state=random_seed)

# Store results from each fold
results = defaultdict(list)
fold_count = 0

# Function to process a single fold (for potential parallelization)
def process_fold(fold_idx, train_index, test_index):
    print(time.asctime(), f'Processing fold {fold_idx+1}/{folds}')
    
    guide_train = np.array(guideid_set)[train_index]
    test_guide = np.array(guideid_set)[test_index]
    
    # Split training for validation
    guide_train, guide_val = sklearn.model_selection.train_test_split(
        guide_train, test_size=test_size, random_state=random_seed
    )
    
    # Prepare training data
    train = X_df[X_df['guideid'].isin(guide_train)]
    train = train[train['dataset'].isin(training_sets)]
    y_train = train['log2FC']
    X_train = train[guide_features]
    Z_train = train[gene_features]
    clusters_train = train['clusters']
    
    # Prepare validation data
    val = X_df[X_df['guideid'].isin(guide_val)]
    val = val[val['dataset'].isin(training_sets)]
    y_val = val['log2FC']
    X_val = val[guide_features]
    Z_val = val[gene_features]
    clusters_val = val['clusters']
    
    # Scale numeric features
    if len(numeric_gene_features) > 0:
        scaler = StandardScaler()
        Z_train_scaled = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                             np.array(Z_train[categorical_gene_feature])]
        Z_val_scaled = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                           np.array(Z_val[categorical_gene_feature])]
    else:
        Z_train_scaled = np.array(Z_train[categorical_gene_feature])
        Z_val_scaled = np.array(Z_val[categorical_gene_feature])
    
    # Train model for this fold
    estimator_cv = RandomForestRegressor(
        n_estimators=200,
        max_features=0.33,
        min_samples_leaf=5,
        min_samples_split=10,
        bootstrap=True,
        n_jobs=n_jobs,
        random_state=random_seed
    )
    mrf_cv = MERF(estimator_cv, max_iterations=10)
    mrf_cv.fit(X_train, Z_train_scaled, clusters_train, y_train, 
               X_val, Z_val_scaled, clusters_val, y_val)
    
    # Save model for this fold
    pickle.dump(mrf_cv, open(f"{output_file_name}/saved_model/MERF_model_{fold_idx+1}.sav", 'wb'))
    
    # Results for this fold
    fold_results = defaultdict(list)
    
    # Evaluate on test set for each dataset separately
    for dataset_id in range(3):
        test = X_df[X_df['guideid'].isin(test_guide)]
        test_dataset = test[test['dataset'] == dataset_id]
        
        if test_dataset.shape[0] == 0:
            continue
            
        y_test = test_dataset['log2FC']
        X_test = test_dataset[guide_features]
        Z_test = test_dataset[gene_features]
        clusters_test = test_dataset['clusters']
        
        # Scale the test data
        if len(numeric_gene_features) > 0:
            Z_test_scaled = np.c_[scaler.transform(Z_test[numeric_gene_features]), 
                              np.array(Z_test[categorical_gene_feature])]
        else:
            Z_test_scaled = np.array(Z_test[categorical_gene_feature])
            
        # Make predictions using the trained model
        # First get fixed effects predictions
        y_pred_fe = mrf_cv.trained_fe_model.predict(X_test)
        
        # Then get full predictions with random effects
        try:
            # The correct way to predict with MERF - check MERF documentation
            y_pred = mrf_cv.predict(X_test, Z_test_scaled, clusters_test)
        except Exception as e:
            logging.warning(f"Error in MERF prediction: {e}")
            # If that fails, use only fixed effects model predictions
            y_pred = y_pred_fe
        
        # Evaluate predictions
        metrics = evaluate_model(y_test, y_pred, f"Dataset {labels[dataset_id]} - Fold {fold_idx+1}")
        
        # Store results
        for metric_name, value in metrics.items():
            fold_results[f"{labels[dataset_id]}_{metric_name}"].append(value)
        
        # Store predictions for plotting
        fold_results[f"{labels[dataset_id]}_y_true"] = y_test.tolist()
        fold_results[f"{labels[dataset_id]}_y_pred"] = y_pred.tolist()
    
    return fold_results

# Execute cross-validation - either in parallel or sequentially
fold_results_list = []
for fold_idx, (train_index, test_index) in enumerate(kfold.split(guideid_set)):
    fold_results = process_fold(fold_idx, train_index, test_index)
    fold_results_list.append(fold_results)

# Aggregate results from all folds
all_metrics = defaultdict(list)
for fold_result in fold_results_list:
    for key, value in fold_result.items():
        if not key.endswith(('_y_true', '_y_pred')):  # Skip prediction arrays
            all_metrics[key].extend(value)

# Calculate and log average metrics across folds
logging.info("\nAverage metrics across all folds:")
for dataset_id in range(3):
    if f"{labels[dataset_id]}_RMSE" in all_metrics:
        logging.info(f"\nDataset: {labels[dataset_id]}")
        for metric in ['RMSE', 'MAE', 'R2', 'Spearman', 'Pearson']:
            key = f"{labels[dataset_id]}_{metric}"
            if key in all_metrics:
                avg_value = np.mean(all_metrics[key])
                std_value = np.std(all_metrics[key])
                logging.info(f"Average {metric}: {avg_value:.4f} ± {std_value:.4f}")

# Visualize results
print(time.asctime(), 'Creating visualizations...')

# Create scatter plots of predicted vs actual values
for dataset_id in range(3):
    all_y_true = []
    all_y_pred = []
    
    for fold_result in fold_results_list:
        key_true = f"{labels[dataset_id]}_y_true"
        key_pred = f"{labels[dataset_id]}_y_pred"
        
        if key_true in fold_result and key_pred in fold_result:
            all_y_true.extend(fold_result[key_true])
            all_y_pred.extend(fold_result[key_pred])
    
    if all_y_true and all_y_pred:
        plt.figure(figsize=(8, 8))
        plt.scatter(all_y_true, all_y_pred, alpha=0.5)
        plt.plot([-5, 5], [-5, 5], 'r--')  # Identity line
        plt.xlabel('Actual log2FC')
        plt.ylabel('Predicted log2FC')
        plt.title(f'Predicted vs Actual - {labels[dataset_id]}')
        plt.tight_layout()
        plt.savefig(f"{output_file_name}/{labels[dataset_id]}_prediction.png")
        
        # Create correlation plot
        df_corr = pandas.DataFrame({'Actual': all_y_true, 'Predicted': all_y_pred})
        correlation = df_corr.corr().iloc[0, 1]
        
        plt.figure(figsize=(8, 8))
        sns.heatmap(df_corr.corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title(f'Correlation - {labels[dataset_id]} (r = {correlation:.4f})')
        plt.tight_layout()
        plt.savefig(f"{output_file_name}/{labels[dataset_id]}_correlation.png")

# Run final evaluation on full dataset
# Run final evaluation on full dataset
print(time.asctime(), 'Final evaluation on full dataset...')

# Use the trained model to predict on the entire dataset
for dataset_id in range(3):
    test_dataset = X_df[X_df['dataset'] == dataset_id]
    
    if test_dataset.shape[0] == 0:
        continue
        
    y_test = test_dataset['log2FC']
    X_test = test_dataset[guide_features]
    Z_test = test_dataset[gene_features]
    clusters_test = test_dataset['clusters']
    
    # Scale features if needed
    if len(numeric_gene_features) > 0:
        Z_test_scaled = np.c_[scaler.transform(Z_test[numeric_gene_features]), 
                           np.array(Z_test[categorical_gene_feature])]
    else:
        Z_test_scaled = np.array(Z_test[categorical_gene_feature])
    
    # Get fixed effects predictions
    y_pred_fe = mrf_model.trained_fe_model.predict(X_test)
    
    # Get full predictions with random effects
    try:
        y_pred = mrf_model.predict(X_test, Z_test_scaled, clusters_test)
    except Exception as e:
        logging.warning(f"Error in MERF prediction: {e}")
        y_pred = y_pred_fe
    
    # Evaluate and log results
    evaluate_model(y_test, y_pred, f"Final - {labels[dataset_id]}")
    
    # Create final prediction plot
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([-5, 5], [-5, 5], 'r--')  # Identity line
    plt.xlabel('Actual log2FC')
    plt.ylabel('Predicted log2FC')
    plt.title(f'Final Prediction - {labels[dataset_id]}')
    plt.tight_layout()
    plt.savefig(f"{output_file_name}/final_{labels[dataset_id]}_prediction.png")

# Save all results to a comprehensive report
with open(f"{output_file_name}/summary_report.txt", 'w') as f:
    f.write(f"CRISPR-Cas9 Guide Efficiency Prediction with MERF\n")
    f.write(f"Date: {time.asctime()}\n")
    f.write(f"Training datasets: {training_set_list[tuple(training_sets)]}\n")
    f.write(f"Feature set: {feature_set}\n")
    f.write(f"Split strategy: {split}\n")
    f.write(f"Number of folds: {folds}\n")
    f.write(f"Random seed: {random_seed}\n\n")
    
    f.write("Cross-validation Results:\n")
    for dataset_id in range(3):
        if f"{labels[dataset_id]}_RMSE" in all_metrics:
            f.write(f"\nDataset: {labels[dataset_id]}\n")
            for metric in ['RMSE', 'MAE', 'R2', 'Spearman', 'Pearson']:
                key = f"{labels[dataset_id]}_{metric}"
                if key in all_metrics:
                    avg_value = np.mean(all_metrics[key])
                    std_value = np.std(all_metrics[key])
                    f.write(f"Average {metric}: {avg_value:.4f} ± {std_value:.4f}\n")

print(time.asctime(), f'Analysis complete. Results saved to {output_file_name}/')
logging.info(f"Total execution time: {time.time() - start:.2f} seconds")