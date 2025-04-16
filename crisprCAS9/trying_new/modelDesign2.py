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
import argparse
import sys
import logging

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

def DataFrame_input(df):
    """Process input DataFrame for CRISPR-Cas9 data"""
    # Filter and clean data
    df = df.dropna()
    logging.info("Initial number of guides: %s" % df.shape[0])
    
    # Calculate median log2FC per gene
    for dataset in range(len(set(df['dataset']))):
        dataset_df = df[df['dataset'] == dataset]
        for gene in set(dataset_df['geneid']):
            gene_df = dataset_df[dataset_df['geneid'] == gene]
            median = statistics.median(gene_df['log2FC'])
            for idx in gene_df.index:
                df.at[idx, 'median'] = median
                df.at[idx, 'nr_guides'] = gene_df.shape[0]
    
    # Filter genes with insufficient guides
    df = df[df['nr_guides'] >= 5]
    logging.info("Guides after filtering: %s" % df.shape[0])
    
    # One-hot encode sequences
    sequence_encoded = []
    num_datasets = len(set(df['dataset']))
    for i in df.index:
        if 'geneid' in df.columns and isinstance(df['geneid'][i], str) and df['geneid'][i].startswith('b'):
            df.at[i, 'geneid'] = int(df['geneid'][i][1:])  # Remove 'b' prefix if present
        if 'sequence' in df.columns and isinstance(df['sequence'][i], str):
            sequence_encoded.append(self_encode(df['sequence'][i]))
        df.at[i, 'intercept'] = 1
        
        # Dummy encode dataset features
        for dataset in range(1, num_datasets):
            df.at[i, f'dataset_{dataset}'] = 1 if df['dataset'][i] == dataset else 0
    
    # Define guide IDs based on split method
    guideids = np.array(list(df['geneid']))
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
        training_seq = find_target(df)
        training_seq = encode_seqarr(training_seq, list(range(34, 41)) + list(range(43, 59)))
        training_seq = training_seq.reshape(training_seq.shape[0], -1)
        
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
    
    # Remove features - KEY FIX: Ensure we're removing all string/object columns
    for feature in drop_features:
        if feature in df.columns:
            df = df.drop(feature, axis=1)
    
    # KEY FIX: Check for any remaining object columns and remove them
    object_columns = df.select_dtypes(include=['object']).columns
    if len(object_columns) > 0:
        logging.info(f"Removing additional object columns: {list(object_columns)}")
        df = df.drop(object_columns, axis=1)
    
    X = df.copy()
    
    # Define gene features for random effects
    gene_fea = ['intercept', 'dataset', "gene_GC_content", "gene_length"]
    for j in range(1, num_datasets):
        gene_fea.append(f'dataset_{j}')
    
    headers = list(X.columns.values)
    gene_features = [item for item in gene_fea if item in headers]
    X_gene = X[gene_features]
    
    if feature_set != 'pasteur':
        guide_features = [item for item in headers if item not in gene_fea]
        
        # KEY FIX: Convert sequence_encoded to a pandas DataFrame and append to X[guide_features]
        sequence_df = pandas.DataFrame(sequence_encoded)
        
        # Handle potentially different shapes of DataFrames
        if len(sequence_df) != len(X):
            # If sequences weren't properly encoded, create dummy columns instead
            logging.warning(f"Mismatch in sequence encoding dimensions: X={X.shape[0]}, sequences={len(sequence_df)}")
            nts = ['A', 'T', 'C', 'G']
            dummy_sequence = np.zeros((X.shape[0], 20*4))
            sequence_encoded = dummy_sequence
        
        # Now create X_guide as a pure DataFrame, not mixing np arrays and pandas
        X_guide = X[guide_features].reset_index(drop=True)
        
        # Add one-hot encoded sequence features as new columns
        nts = ['A', 'T', 'C', 'G']
        sequence_columns = []
        for i in range(20):  # 20nt for CRISPR-Cas9 guides
            for j in range(len(nts)):
                col_name = f'sequence_{i+1}_{nts[j]}'
                sequence_columns.append(col_name)
                if isinstance(sequence_encoded, list):
                    sequence_encoded = np.array(sequence_encoded)
                X_guide[col_name] = sequence_encoded[:, i*4+j] if i*4+j < sequence_encoded.shape[1] else 0
        
        guide_features = list(X_guide.columns)
    
    logging.info('Guide features: %d\n%s' % (len(guide_features), ", ".join(guide_features)))
    logging.info('Gene features: %d\n%s' % (len(gene_features), ", ".join(gene_features)))
    
    # Debug step - Check datatypes
    logging.info("X_guide dtypes:")
    for col, dtype in X_guide.dtypes.items():
        if dtype == 'object':
            logging.warning(f"Column {col} still has object dtype!")
    
    return X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col

# Load and combine datasets
cui = pandas.read_csv(datasets[0], sep="\t")
# Convert only numeric columns to float
numeric_cols = ['log2FC', 'gene_length', 'gene_GC_content', 
               'distance_start_codon', 'distance_start_codon_perc',
               'MFE_hybrid_full', 'CRISPRoff_score']
cui[numeric_cols] = cui[numeric_cols].astype(float)
cui['dataset'] = [0] * cui.shape[0]
cui = cui.sample(frac=1, random_state=random_seed).reset_index(drop=True)

rousset = pandas.read_csv(datasets[1], sep="\t")
# Convert only numeric columns to float
rousset[numeric_cols] = rousset[numeric_cols].astype(float)
rousset['dataset'] = [1] * rousset.shape[0]
rousset = rousset.sample(frac=1, random_state=random_seed).reset_index(drop=True)

wang = pandas.read_csv(datasets[2], sep="\t")
# Convert only numeric columns to float
wang[numeric_cols] = wang[numeric_cols].astype(float)
wang['dataset'] = [2] * wang.shape[0]
wang = wang.sample(frac=1, random_state=random_seed).reset_index(drop=True)

combined = pandas.concat([cui, rousset], ignore_index=True)
combined = pandas.concat([combined, wang], ignore_index=True)
combined = combined.sample(frac=1, random_state=random_seed).reset_index(drop=True)

# Log dataset sizes
for i, dataset in enumerate(datasets):
    open(logging_file, 'a').write("Guides in %s: %d\n" % (labels[i], [cui, rousset, wang][i].shape[0]))
open(logging_file, 'a').write("Training on: %s\n" % training_set_list[tuple(training_sets)])

# Process input data
X_gene, X_guide, y, gene_features, guide_features, guideids, clusters, medians, dataset_col = DataFrame_input(combined)
open(logging_file, 'a').write("Number of gene clusters: %d\n" % len(set(clusters)))
open(logging_file, 'a').write("Input processing time: %.2f s\n\n" % (time.time() - start))

# Create combined DataFrame
# KEY FIX: Use astype to ensure numeric types when creating the combined DataFrame
ref_length = len(y)

# Ensure all arrays are the same length
X_df_parts = {
    **{col: X_gene[col].astype(float).values[:ref_length] for col in gene_features},
    **{col: X_guide[col].astype(float).values[:ref_length] for col in guide_features},
    'log2FC': y.astype(float),
    'clusters': clusters[:ref_length] if len(clusters) > ref_length else clusters,
    'guideid': guideids[:ref_length] if len(guideids) > ref_length else guideids,
    'median': medians.astype(float)[:ref_length] if len(medians) > ref_length else medians,
    'dataset': dataset_col.astype(int)[:ref_length] if len(dataset_col) > ref_length else dataset_col
}

# Double-check all lengths are the same
lengths = {key: len(value) for key, value in X_df_parts.items()}
assert len(set(lengths.values())) == 1, f"Inconsistent lengths: {lengths}"

# Add this code right before creating X_df
lengths = {key: len(value) if hasattr(value, '__len__') else 1 for key, value in X_df_parts.items()}
print("Column lengths:")
for key, length in lengths.items():
    print(f"{key}: {length}")

X_df = pandas.DataFrame(X_df_parts)
X_df = X_df.loc[:, ~X_df.columns.duplicated()]

guideid_set = list(set(guideids))

# Separate numeric and categorical gene features
numeric_gene_features = [i for i in gene_features if 'dataset' not in i and i != 'intercept']
categorical_gene_feature = [i for i in gene_features if 'dataset' in i or i == 'intercept']

logging.info("Numeric gene features: %s" % numeric_gene_features)
logging.info("Categorical gene features: %s" % categorical_gene_feature)

# Define conversion function for hyperopt parameters
def convert_int_params(names, params):
    """Convert parameters to integers where needed"""
    for int_type in names:
        raw_val = params[int_type]
        if raw_val is not None:
            try:
                params[int_type] = int(raw_val)
            except ValueError:
                pass
    return params

# Initialize model
if model == 'autosklearn_rf':
    estimator = RandomForestRegressor(
        bootstrap=False, criterion='friedman_mse', max_depth=None,
        max_features=0.22442857329791677, max_leaf_nodes=None,
        min_impurity_decrease=0.0, min_samples_leaf=18,
        min_samples_split=16, min_weight_fraction_leaf=0.0,
        n_estimators=512, n_jobs=1, verbose=0, warm_start=False,
        random_state=random_seed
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
    if model == 'hyperopt':
        from hyperopt import hp, tpe, Trials, fmin, STATUS_OK
        # from hyperopt.early_stop import no_progress_loss
        
        # Define search space
        space = {
            'bootstrap': hp.choice('bootstrap', [True, False]),
            'n_estimators': hp.choice('n_estimators', np.arange(50, 1000, 10)),
            'max_features': hp.uniform('max_features', 0.0, 1.0),
            'max_depth': hp.quniform('max_depth', 2, 30, 1),
            'min_samples_leaf': hp.choice('min_samples_leaf', np.arange(1, 20, 1)),
            'min_samples_split': hp.choice('min_samples_split', np.arange(2, 20, 1))
        }
        
        def objective_sklearn(params):
            """Objective function for hyperparameter optimization"""
            int_types = ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']
            params = convert_int_params(int_types, params)
            
            estimator = RandomForestRegressor(
                criterion='friedman_mse',
                random_state=random_seed,
                **params
            )
            
            # 5-fold CV
            kf = sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=random_seed)
            scores = []
            
            for train_index, test_index in kf.split(guideid_set):
                guide_train = np.array(guideid_set)[train_index]
                test_index = np.array(guideid_set)[test_index]
                
                guide_train, guide_val = sklearn.model_selection.train_test_split(
                    guide_train, test_size=test_size, random_state=random_seed
                )
                
                # Prepare data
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
                
                # Check for non-numeric columns
                import pandas as pd
                for col in X_train.columns:
                    if X_train[col].dtype == 'object':
                        logging.warning(f"Non-numeric column found in X_train: {col}")
                        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
                        X_val[col] = pd.to_numeric(X_val[col], errors='coerce')
                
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
                
                # Test set
                test = X_df[X_df['guideid'].isin(test_index)]
                y_test = test['log2FC']
                X_test = test[guide_features]
                clusters_test = test['clusters']
                
                # Train and evaluate
                mrf_lgbm = MERF(estimator, max_iterations=10)
                try:
                    mrf_lgbm.fit(X_train, Z_train_scaled, clusters_train, y_train, 
                                X_val, Z_val_scaled, clusters_val, y_val)
                    
                    # Collect predictions using trained fixed-effects model only
                    d = defaultdict(list)
                    d['log2FC'] += list(y_test)
                    d['pred'] += list(mrf_lgbm.trained_fe_model.predict(X_test))
                    d['clusters'] += list(clusters_test)
                    d['dataset'] += list(test['dataset'])
                    
                    D = pandas.DataFrame.from_dict(d)
                    
                    # Calculate gene-level Spearman correlations
                    for k in range(3):
                        D_dataset = D[D['dataset'] == k]
                        for j in set(D_dataset['clusters']):
                            D_gene = D_dataset[D_dataset['clusters'] == j]
                            if len(D_gene) >= 2:  # Need at least 2 points for correlation
                                sr, _ = spearmanr(D_gene['log2FC'], D_gene['pred'])
                                scores.append(-sr)
                except Exception as e:
                    logging.error(f"Error in model fitting: {str(e)}")
                    # Return a high loss to indicate failure
                    return {'loss': 1.0, 'params': params, 'status': STATUS_OK}
            
            score = np.median(scores) if scores else 1.0
            return {'loss': score, 'params': params, 'status': STATUS_OK}
        
        # Run optimization
        n_trials = 100
        trials = Trials()
        # def patched_fmin(fn, space, algo, max_evals, trials, early_stop_fn, rstate):
        #     from hyperopt import fmin as real_fmin
            
        #     # Create a wrapper for rstate if needed
        #     class RandomStateWrapper:
        #         def __init__(self, rstate):
        #             self.rstate = rstate
                
        #         def integers(self, *args, **kwargs):
        #             return self.rstate.randint(*args, **kwargs)
                
        #         def __getattr__(self, name):
        #             return getattr(self.rstate, name)
            
        #     wrapped_rstate = RandomStateWrapper(rstate)
            
        #     # Call fmin with explicit keyword arguments
        #     return real_fmin(
        #         fn=fn, 
        #         space=space, 
        #         algo=algo, 
        #         max_evals=max_evals, 
        #         trials=trials,
        #         rstate=wrapped_rstate
        #     )
        # Use fmin directly without the patching approach
        from hyperopt import fmin, tpe, Trials

        # Solution 1: Use randint directly
        rstate = np.random.RandomState(random_seed)
        best = fmin(
            fn=objective_sklearn,
            space=space,
            algo=tpe.suggest,
            max_evals=n_trials,
            trials=trials,
            rstate=rstate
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
        
        # Convert integer parameters
        int_types = ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']
        params = convert_int_params(int_types, params)
        
        estimator = RandomForestRegressor(
            criterion='friedman_mse',
            random_state=random_seed,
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
    # Verify all columns are numeric
    for col in X_all.columns:
        if X_all[col].dtype == 'object':
            X_all[col] = pandas.to_numeric(X_all[col], errors='coerce')
    
    guide_train, guide_val = sklearn.model_selection.train_test_split(
        guideid_set, test_size=test_size, random_state=random_seed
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
        Z_train_scaled = np.c_[scaler.fit_transform(Z_train[numeric_gene_features]), 
                             np.array(Z_train[categorical_gene_feature])]
        Z_val_scaled = np.c_[scaler.transform(Z_val[numeric_gene_features]), 
                            np.array(Z_val[categorical_gene_feature])]
    else:
        Z_train_scaled = np.array(Z_train[categorical_gene_feature])
        Z_val_scaled = np.array(Z_val[categorical_gene_feature])
    
    # Train final model
    estimator = RandomForestRegressor(
    n_estimators=100, 
    random_state=args.random_seed
    )
    mrf_lgbm = MERF(estimator, max_iterations=10)
    mrf_lgbm.fit(X_train, Z_train_scaled, clusters_train, y_train, 
                X_val, Z_val_scaled, clusters_val, y_val)
    
    # Save trained model and feature information
    filename = output_file_name + '/saved_model/CRISPR_headers.sav'
    pickle.dump(guide_features, open(filename, 'wb'))
    filename = output_file_name + '/saved_model/Merf_model.sav'
    pickle.dump(mrf_lgbm, open(filename, 'wb'))
    
    # Feature importance analysis
    if hasattr(estimator, 'feature_importances_'):
        feature_importance = estimator.feature_importances_
        sorted_idx = np.argsort(feature_importance)
        fig = plt.figure(figsize=(10, 10))
        plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
        plt.yticks(range(len(sorted_idx)), np.array(guide_features)[sorted_idx])
        plt.tight_layout()
        plt.savefig(output_file_name + '/feature_importance.png')
        
        # Save feature importance scores
        feature_importance_df = pandas.DataFrame({
            'Feature': np.array(guide_features),
            'Importance': feature_importance
        })
        feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)
        feature_importance_df.to_csv(output_file_name + '/feature_importance.tsv', sep='\t', index=False)
    
    print(time.asctime(), 'Model training completed.')

# Perform cross-validation
print(time.asctime(), 'Starting cross-validation...')
open(logging_file, 'a').write("Cross-validation:\n")

# Initialize stratified k-fold
kfold = sklearn.model_selection.KFold(n_splits=folds, shuffle=True, random_state=random_seed)

# Store results from each fold
results = defaultdict(list)
fold_count = 0

for train_index, test_index in kfold.split(guideid_set):
    fold_count += 1
    print(time.asctime(), 'Fold', fold_count, '/', folds)
    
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
    
    # Fix any non-numeric columns
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            X_train[col] = pandas.to_numeric(X_train[col], errors='coerce')
            X_val[col] = pandas.to_numeric(X_val[col], errors='coerce')
    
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
    
    # Train model
    mrf_cv = MERF(estimator, max_iterations=10)
    mrf_cv.fit(X_train, Z_train_scaled, clusters_train, y_train, 
               X_val, Z_val_scaled, clusters_val, y_val)
    
    # Save model for this fold
    filename = output_file_name + '/saved_model/MERF_model_%d.sav' % fold_count
    pickle.dump(mrf_cv, open(filename, 'wb'))
    
    # Evaluate on test set
    test = X_df[X_df['guideid'].isin(test_guide)]
    for dataset_id in range(3):
        test_dataset = test[test['dataset'] == dataset_id]
        if test_dataset.shape[0] == 0:
            continue
            
        y_test = test_dataset['log2FC']
        X_test = test_dataset[guide_features]
        clusters_test = test_dataset['clusters']
        
        # Fix any non-numeric columns in test data
        for col in X_test.columns:
            if X_test[col].dtype == 'object':
                X_test[col] = pandas.to_numeric(X_test[col], errors='coerce')
        
        # Make predictions
        y_pred = mrf_cv.trained_fe_model.predict(X_test)
        
        # Store predictions for analysis
        results['fold'].extend([fold_count] * len(y_test))
        results['dataset'].extend([dataset_id] * len(y_test))
        results['guide_id'].extend(test_dataset['guideid'])
        results['gene_id'].extend(test_dataset['clusters'])
        results['true'].extend(y_test)
        results['pred'].extend(y_pred)
        
        # Calculate metrics
        metrics = evaluate_model(y_test, y_pred, f"Dataset {labels[dataset_id]} - Fold {fold_count}")
        
        # Log gene-level correlations
        gene_correlations = []
        for gene in set(test_dataset['clusters']):
            gene_data = test_dataset[test_dataset['clusters'] == gene]
            if len(gene_data) >= 2:  # Need at least 2 points for correlation
                gene_true = gene_data['log2FC']
                gene_pred = mrf_cv.trained_fe_model.predict(gene_data[guide_features])
                sr, _ = spearmanr(gene_true, gene_pred)
                gene_correlations.append(sr)
        
        if gene_correlations:
            avg_gene_corr = np.mean(gene_correlations)
            median_gene_corr = np.median(gene_correlations)
            logging.info(f"Dataset {labels[dataset_id]} - Fold {fold_count} - Avg Gene Spearman: {avg_gene_corr:.4f}")
            logging.info(f"Dataset {labels[dataset_id]} - Fold {fold_count} - Median Gene Spearman: {median_gene_corr:.4f}")

# Convert results to DataFrame and save
results_df = pandas.DataFrame(results)
results_df.to_csv(output_file_name + '/cv_predictions.tsv', sep='\t', index=False)

# Analyze overall performance
print(time.asctime(), 'Analyzing overall performance...')

# Calculate metrics by dataset
for dataset_id in range(3):
    dataset_results = results_df[results_df['dataset'] == dataset_id]
    if len(dataset_results) > 0:
        y_true = dataset_results['true']
        y_pred = dataset_results['pred']
        metrics = evaluate_model(y_true, y_pred, f"Overall - Dataset {labels[dataset_id]}")
        
        # Calculate gene-level correlations
        gene_correlations = []
        for gene in set(dataset_results['gene_id']):
            gene_data = dataset_results[dataset_results['gene_id'] == gene]
            if len(gene_data) >= 2:
                sr, _ = spearmanr(gene_data['true'], gene_data['pred'])
                gene_correlations.append(sr)
        
        if gene_correlations:
            avg_gene_corr = np.mean(gene_correlations)
            median_gene_corr = np.median(gene_correlations)
            logging.info(f"Dataset {labels[dataset_id]} - Overall - Avg Gene Spearman: {avg_gene_corr:.4f}")
            logging.info(f"Dataset {labels[dataset_id]} - Overall - Median Gene Spearman: {median_gene_corr:.4f}")

# Create overall scatter plot
plt.figure(figsize=(10, 10))
for dataset_id in range(3):
    dataset_results = results_df[results_df['dataset'] == dataset_id]
    if len(dataset_results) > 0:
        plt.scatter(dataset_results['true'], dataset_results['pred'], 
                   alpha=0.5, label=f"Dataset {labels[dataset_id]}")

plt.xlabel('True log2FC')
plt.ylabel('Predicted log2FC')
plt.title('Prediction Performance Across Datasets')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(output_file_name + '/overall_performance.png')

# Calculate overall metrics
y_true_all = results_df['true']
y_pred_all = results_df['pred']
metrics_all = evaluate_model(y_true_all, y_pred_all, "Overall - All Datasets")

# Report execution time
end = time.time()
total_time = end - start
logging.info(f"Total execution time: {total_time:.2f} seconds")
print(f"Execution completed in {total_time:.2f} seconds. Results saved to {output_file_name} directory.")