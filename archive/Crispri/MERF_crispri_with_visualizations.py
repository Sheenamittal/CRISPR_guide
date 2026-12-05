import pandas
from merf import MERF
import sklearn.model_selection
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from scipy.stats import spearmanr,pearsonr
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
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Try to import Levenshtein, use fallback if not available
try:
    from Levenshtein import distance as levenshtein_distance
    LEVENSHTEIN_AVAILABLE = True
except ImportError:
    LEVENSHTEIN_AVAILABLE = False
    logging.warning("Levenshtein module not available. Sequence similarity analysis will be skipped.")

warnings.filterwarnings('ignore')
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif']='Arial'
mpl.rcParams['font.size']=14
mpl.rcParams['legend.title_fontsize']=10
mpl.rcParams['legend.fontsize']=10
mpl.rcParams['xtick.labelsize']=12
mpl.rcParams['ytick.labelsize']=12
mpl.rcParams['figure.figsize']=[5,5]
import time
start=time.time()

# Globals used across training/evaluation sections
train_losses_iterations = []
val_losses_iterations = []

# ==================== ADVANCED VISUALIZATION FUNCTIONS ====================

def plot_learning_curves(output_folder, train_losses, val_losses, train_stds=None, val_stds=None):
    """Plot learning curves showing train and validation loss over iterations."""
    plt.figure(figsize=(8, 6))
    iterations = range(1, len(train_losses) + 1)
    
    plt.plot(iterations, train_losses, 'o-', label='Training Loss', linewidth=2, markersize=6)
    plt.plot(iterations, val_losses, 's-', label='Validation Loss', linewidth=2, markersize=6)
    
    if train_stds is not None and val_stds is not None:
        plt.fill_between(iterations, 
                         np.array(train_losses) - np.array(train_stds),
                         np.array(train_losses) + np.array(train_stds),
                         alpha=0.2)
        plt.fill_between(iterations, 
                         np.array(val_losses) - np.array(val_stds),
                         np.array(val_losses) + np.array(val_stds),
                         alpha=0.2)
    
    plt.xlabel('MERF Iteration', fontsize=14)
    plt.ylabel('Mean Squared Error', fontsize=14)
    plt.title('Learning Curves: Model Convergence', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/learning_curves.svg', dpi=400)
    plt.close()
    logging.info("Learning curves plot saved")


def plot_residuals(output_folder, predictions, actuals, datasets, labels):
    """Plot residuals (actual - predicted) against predicted values."""
    residuals = np.array(actuals) - np.array(predictions)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Overall residual plot
    axes[0].scatter(predictions, residuals, alpha=0.3, s=10)
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    
    # Add trend line
    z = np.polyfit(predictions, residuals, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(predictions), max(predictions), 100)
    axes[0].plot(x_line, p(x_line), "b-", linewidth=2, 
                 label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
    
    axes[0].set_xlabel('Predicted log2FC', fontsize=14)
    axes[0].set_ylabel('Residuals (Actual - Predicted)', fontsize=14)
    axes[0].set_title('Residual Plot: All Datasets', fontsize=16)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Dataset-specific residual plot
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i, label in enumerate(labels):
        mask = np.array(datasets) == i
        if sum(mask) > 0:
            axes[1].scatter(np.array(predictions)[mask], 
                          residuals[mask], 
                          alpha=0.4, s=10, 
                          color=colors[i], label=label)
    
    axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted log2FC', fontsize=14)
    axes[1].set_ylabel('Residuals', fontsize=14)
    axes[1].set_title('Residuals by Dataset', fontsize=16)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_folder}/residual_plots.svg', dpi=400)
    plt.close()
    logging.info("Residual plots saved")


def perform_ablation_study(output_folder, X_df, guide_features, gene_features, 
                          training_sets, guideid_set, test_size, random_seed,
                          estimator, numeric_gene_features, categorical_gene_feature):
    """Ablation study: Remove feature groups and measure performance drop."""
    # Define feature groups for ablation
    feature_groups = {
        'Sequence (1-hot)': [f for f in guide_features if 'sequence_' in f],
        'Distance Features': [f for f in guide_features if 'distance_' in f],
        'Thermodynamic': [f for f in guide_features if any(x in f for x in ['MFE', 'deltaG', 'fold'])],
        'GC Content': [f for f in guide_features if 'GC' in f],
        'Off-target': [f for f in guide_features if 'off_target' in f]
    }
    
    results = {'Feature Group': [], 'Spearman R': [], 'Drop from Full': []}
    
    # Full model performance
    guide_train, guide_val = sklearn.model_selection.train_test_split(
        guideid_set, test_size=test_size, random_state=random_seed)
    
    train = X_df[X_df['guideid'].isin(guide_train)]
    train = train[train['dataset'].isin(training_sets)]
    val = X_df[X_df['guideid'].isin(guide_val)]
    val = val[val['dataset'].isin(training_sets)]
    
    # Train full model
    from copy import deepcopy
    mrf_full = MERF(deepcopy(estimator), max_iterations=10)
    scaler = StandardScaler()
    
    if len(numeric_gene_features) > 0:
        Z_train_full = np.c_[scaler.fit_transform(train[numeric_gene_features]), 
                             np.array(train[categorical_gene_feature])]
        Z_val_full = np.c_[scaler.transform(val[numeric_gene_features]), 
                           np.array(val[categorical_gene_feature])]
    else:
        Z_train_full = np.array(train[categorical_gene_feature])
        Z_val_full = np.array(val[categorical_gene_feature])
    
    mrf_full.fit(train[guide_features], Z_train_full, train['clusters'], train['log2FC'],
                 val[guide_features], Z_val_full, val['clusters'], val['log2FC'])
    
    pred_full = mrf_full.trained_fe_model.predict(val[guide_features])
    full_spearman = spearmanr(val['log2FC'], pred_full)[0]
    
    results['Feature Group'].append('Full Model')
    results['Spearman R'].append(full_spearman)
    results['Drop from Full'].append(0.0)
    
    # Ablation for each feature group
    for group_name, features_to_remove in feature_groups.items():
        if not features_to_remove:
            continue
            
        ablated_features = [f for f in guide_features if f not in features_to_remove]
        
        if len(ablated_features) == 0:
            continue
        
        mrf_ablated = MERF(deepcopy(estimator), max_iterations=10)
        mrf_ablated.fit(train[ablated_features], Z_train_full, train['clusters'], train['log2FC'],
                       val[ablated_features], Z_val_full, val['clusters'], val['log2FC'])
        
        pred_ablated = mrf_ablated.trained_fe_model.predict(val[ablated_features])
        ablated_spearman = spearmanr(val['log2FC'], pred_ablated)[0]
        
        results['Feature Group'].append(group_name)
        results['Spearman R'].append(ablated_spearman)
        results['Drop from Full'].append(full_spearman - ablated_spearman)
    
    results_df = pandas.DataFrame(results)
    results_df.to_csv(f'{output_folder}/ablation_study_results.csv', sep='\t', index=False)
    
    # Plot ablation results
    plt.figure(figsize=(10, 6))
    colors = ['green' if x == 0 else 'red' for x in results_df['Drop from Full']]
    plt.barh(results_df['Feature Group'], results_df['Drop from Full'], color=colors, alpha=0.7)
    plt.xlabel('Spearman R Drop (Full Model - Ablated)', fontsize=14)
    plt.ylabel('Removed Feature Group', fontsize=14)
    plt.title('Ablation Study: Feature Importance', fontsize=16)
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{output_folder}/ablation_study.svg', dpi=400)
    plt.close()
    logging.info("Ablation study completed and saved")


def plot_cross_dataset_heatmap(output_folder, X_df, guide_features, gene_features,
                               guideid_set, test_size, random_seed, estimator,
                               numeric_gene_features, categorical_gene_feature, labels):
    """Cross-dataset generalization heatmap."""
    datasets_available = sorted(X_df['dataset'].unique())
    n_datasets = len(datasets_available)
    
    spearman_matrix = np.zeros((n_datasets, n_datasets))
    
    from copy import deepcopy
    
    for train_idx in datasets_available:
        for test_idx in datasets_available:
            guide_train_temp, guide_val_temp = sklearn.model_selection.train_test_split(
                guideid_set, test_size=test_size, random_state=random_seed)
            
            train = X_df[X_df['guideid'].isin(guide_train_temp)]
            train = train[train['dataset'] == train_idx]
            
            if len(train) < 50:
                spearman_matrix[int(train_idx), int(test_idx)] = np.nan
                continue
            
            test = X_df[X_df['dataset'] == test_idx]
            
            scaler = StandardScaler()
            if len(numeric_gene_features) > 0:
                Z_train = np.c_[scaler.fit_transform(train[numeric_gene_features]), 
                               np.array(train[categorical_gene_feature])]
                Z_test = np.c_[scaler.transform(test[numeric_gene_features]), 
                              np.array(test[categorical_gene_feature])]
            else:
                Z_train = np.array(train[categorical_gene_feature])
                Z_test = np.array(test[categorical_gene_feature])
            
            mrf_temp = MERF(deepcopy(estimator), max_iterations=5)
            val_subset = train.sample(n=min(100, len(train)//5), random_state=42)
            if len(numeric_gene_features) > 0:
                Z_val = np.c_[scaler.transform(val_subset[numeric_gene_features]), 
                             np.array(val_subset[categorical_gene_feature])]
            else:
                Z_val = np.array(val_subset[categorical_gene_feature])
            
            try:
                mrf_temp.fit(train[guide_features], Z_train, train['clusters'], train['log2FC'],
                            val_subset[guide_features], Z_val, val_subset['clusters'], 
                            val_subset['log2FC'])
                
                pred_test = mrf_temp.trained_fe_model.predict(test[guide_features])
                spearman = spearmanr(test['log2FC'], pred_test)[0]
                spearman_matrix[int(train_idx), int(test_idx)] = spearman
            except:
                spearman_matrix[int(train_idx), int(test_idx)] = np.nan
    
    # Plot heatmap
    plt.figure(figsize=(8, 7))
    sns.heatmap(spearman_matrix, annot=True, fmt='.3f', cmap='RdYlGn', center=0.5,
                xticklabels=[labels[int(i)] for i in datasets_available],
                yticklabels=[labels[int(i)] for i in datasets_available],
                vmin=0, vmax=1, cbar_kws={'label': 'Spearman R'})
    plt.xlabel('Test Dataset', fontsize=14)
    plt.ylabel('Train Dataset', fontsize=14)
    plt.title('Cross-Dataset Generalization', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/cross_dataset_heatmap.svg', dpi=400)
    plt.close()
    logging.info("Cross-dataset heatmap saved")


def plot_sequence_similarity_histogram(output_folder, X_df, guideid_set, 
                                      train_test_split_ratio, random_seed):
    """Sequence similarity histogram between train and test sets."""
    if not LEVENSHTEIN_AVAILABLE:
        logging.warning("Skipping sequence similarity histogram - Levenshtein module not available")
        return
    
    guide_train, guide_test = sklearn.model_selection.train_test_split(
        guideid_set, test_size=train_test_split_ratio, 
        random_state=random_seed)
    
    train_seqs = X_df[X_df['guideid'].isin(guide_train)]['sequence_30nt'].values
    test_seqs = X_df[X_df['guideid'].isin(guide_test)]['sequence_30nt'].values
    
    # Calculate pairwise Levenshtein distances (sample for speed)
    n_samples = min(500, len(test_seqs))
    test_sample = np.random.choice(test_seqs, n_samples, replace=False)
    train_sample = np.random.choice(train_seqs, min(1000, len(train_seqs)), replace=False)
    
    min_distances = []
    for test_seq in test_sample:
        distances = [levenshtein_distance(test_seq, train_seq) for train_seq in train_sample[:100]]
        min_distances.append(min(distances))
    
    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(min_distances, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    plt.axvline(x=5, color='red', linestyle='--', linewidth=2, 
                label='Similarity Threshold (distance=5)')
    plt.xlabel('Minimum Levenshtein Distance to Training Set', fontsize=14)
    plt.ylabel('Frequency (Test Sequences)', fontsize=14)
    plt.title('Train-Test Sequence Similarity Distribution', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_folder}/sequence_similarity_histogram.svg', dpi=400)
    plt.close()
    
    logging.info(f"Sequence similarity stats - Mean: {np.mean(min_distances):.2f}, "
                f"Median: {np.median(min_distances):.2f}, "
                f"% with distance > 5: {100*sum(np.array(min_distances) > 5)/len(min_distances):.1f}%")

# ==================== ARGUMENT PARSING ====================

import argparse
import sys
class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)
parser = MyParser(usage='python %(prog)s datasets [options]',formatter_class=argparse.RawTextHelpFormatter,description="""
This is used to separate gene and guide effects using MERF (tested version 1.0).

Example: python MERF_crispri.py -training 0,1,2
                  """)
parser.add_argument("-training", type=str, default='0,1,2', 
                    help="""
Which datasets to use: 
    0: E75 Rousset
    1: E18 Cui
    2: Wang
    0,1: E75 Rousset & E18 Cui
    0,2: E75 Rousset & Wang
    1,2: E18 Cui & Wang
    0,1,2: all 3 datasets
default: 0,1,2""")
parser.add_argument("-o", "--output", default="results", help="output folder name. default: results")
parser.add_argument("-c", "--choice", default="", help="If train on simplified random-effect model with CAI values, -c CAI; or use feature set from the Pasteur model -c pasteur. default: None")
parser.add_argument("-s", "--split", default='gene', help="train-test split stratege. gene/gene_dropdistance. guide_dropdistance: To test the models without distance associated features. default: gene")
parser.add_argument("-F", "--feature_set", default='all',type=str, help="feature set for training. all/pasteur. Pasteur: sequence features used for Pasteur model. default: all")
parser.add_argument("-f","--folds", type=int, default=10, help="Fold of cross validation, default: 10")
parser.add_argument("-t","--test_size", type=float, default=0.2, help="Test size for spliting datasets, default: 0.2")
parser.add_argument("-r","--random_seed", type=int, default=111, help="random seed for train-test split, default: 111")
parser.add_argument("-m","--model", type=str, default='hyperopt', help="""
                    tree-based model for fixed-effect model, 
                    autosklearn_rf: optimized model from auto-sklearn to predict depletion; 
                    hyperopt: hyperparameter tunning using hyperopt.;
                    default: hyperopt""")
parser.add_argument("-S","--saved_cv_models", type=str, default=None, help="The folder including saved models for 10-fold CV or trained with all samples, named after format of MERF_model_N.sav (for CV, N=0-9 iteration) or Merf_model.sav (for all samples), default: None")
parser.add_argument("--enable_advanced_plots", action='store_true', help="Enable advanced visualization plots (learning curves, residuals, ablation, etc.)")

args = parser.parse_args()
training_sets=args.training
split=args.split
feature_set=args.feature_set
folds=args.folds
test_size=args.test_size
random_seed=args.random_seed
model=args.model
saved_cv_models=args.saved_cv_models
enable_advanced_plots=args.enable_advanced_plots

if training_sets != None:
    if ',' in training_sets:
        training_sets=[int(i) for i in training_sets.split(",")]
    else:
        training_sets=[int(training_sets)]
else:
    training_sets=list(range(3))
    
output_file_name=args.output
choice=args.choice
    
try:
    os.mkdir(output_file_name)
except:
    overwrite=input("File exists, do you want to overwrite? (y/n)")
    if overwrite == "y":
        os.system("rm -r %s"%output_file_name)
        os.mkdir(output_file_name)
    elif overwrite =="n":
        output_file_name=input("Please give a new output file name:")
        os.mkdir(output_file_name)
    else:
        print("Please input valid choice..\nAbort.")
        sys.exit()
        
open(output_file_name + '/log.txt','a').write(time.asctime())
open(output_file_name + '/log.txt','a').write("Python script: %s\n"%sys.argv[0])
open(output_file_name + '/log.txt','a').write("Parsed arguments: %s\n\n"%args)    

datasets = ['./0_Datasets/E75_Rousset.csv', './0_Datasets/E18_Cui.csv', './0_Datasets/Wang_dataset.csv']
training_set_list={tuple([0]): "E75 Rousset",tuple([1]): "E18 Cui",tuple([2]): "Wang", tuple([0,1]): "E75 Rousset & E18 Cui", tuple([0,2]): "E75 Rousset & Wang",  tuple([1,2]): "E18 Cui & Wang",tuple([0,1,2]): "all 3 datasets"}

logging_file= output_file_name+"/log.txt"
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(filename=logging_file,format='%(asctime)s - %(message)s', level=logging.INFO)

# ==================== HELPER FUNCTIONS ====================

def self_encode(sequence):
    integer_encoded=np.zeros([len(sequence),4],dtype=np.float64)
    nts=['A','T','C','G']
    for i in range(len(sequence)):
        integer_encoded[i,nts.index(sequence[i])]=1
    sequence_one_hot_encoded = integer_encoded.flatten()
    return sequence_one_hot_encoded

def encode(seq):
    return np.array([[int(b==p) for b in seq] for p in ["A","T","G","C"]])

def find_target(df,before=20,after=20):
    from Bio import SeqIO
    fasta_sequences = SeqIO.parse(open("../0_Datasets/NC_000913.3.fasta"),'fasta')    
    for fasta in fasta_sequences:
        reference_fasta=fasta.seq 
    extended_seq=[]
    for i in df.index.values:
        if df["genome_pos_5_end"][i] > df["genome_pos_3_end"][i]:
            extended_seq.append(str(reference_fasta[df["genome_pos_3_end"][i]-1-after:df["genome_pos_5_end"][i]+before].reverse_complement()))
        else:
            extended_seq.append(str(reference_fasta[df["genome_pos_5_end"][i]-1-before:df["genome_pos_3_end"][i]+after]))
    return extended_seq

def encode_seqarr(seq,r):
    X = np.array([encode(''.join([s[i] for i in r])) for s in seq])
    X = X.reshape(X.shape[0], -1)
    return X

def DataFrame_input(df):
    df=df[(df['gene_essentiality']==1)&(df['intergenic']==0)&(df['coding_strand']==1)]
    df=df.dropna()
    logging.info("Number of guides for essential genes: %s \n" % df.shape[0])
    
    for dataset in range(len(set(df['dataset']))):
        dataset_df=df[df['dataset']==dataset]
        for i in list(set(dataset_df['geneid'])):
            gene_df=dataset_df[dataset_df['geneid']==i]
            median=statistics.median(gene_df['log2FC'])
            for j in gene_df.index:
                df.at[j,'median']=median
                df.at[j,'nr_guides']=gene_df.shape[0]
    
    if 'CAI' in choice:
        cai=pandas.read_csv('NC_000913.3_CAI_values.csv',sep='\t',index_col=0)
    
    df=df[df['nr_guides']>=5]
    logging.info("Number of guides after filtering: %s \n" % df.shape[0])
    
    sequence_encoded=[]
    numbers_dataset=len(set(df['dataset']))
    for i in df.index:
        if 'CAI' in choice:
            try:
                df.at[i,'CAI']=float(cai['CAI'][df['geneid'][i]])
            except KeyError:
                df.at[i,'CAI']=0
        df.at[i,'geneid']=int(df['geneid'][i][1:])
        sequence_encoded.append(self_encode(df['sequence_30nt'][i]))  
        df.at[i,'intercept']=1
        for dataset in range(1,numbers_dataset):
            if df['dataset'][i]==dataset:
                df.at[i,'dataset_%s'%dataset]=1
            else:
                df.at[i,'dataset_%s'%dataset]=0
    
    guideids=np.array(list(df['geneid']))
    clusters=list(df['geneid'])
    medians=np.array(df['median'])
    dataset_col=np.array(df['dataset'])
    y=np.array(df['log2FC'],dtype=float)
    
    if feature_set=='pasteur':
        nts=["A","T","G","C"]
        training_seq=find_target(df)
        training_seq=encode_seqarr(training_seq,list(range(34,41))+list(range(43,59)))
        training_seq=training_seq.reshape(training_seq.shape[0],-1)
        guide_features=list()
        for j in range(len(nts)):
            for i in range(14,20):
                guide_features.append('sequence_%s_%s'%(i+1,nts[j]))
            for i in range(1):
                guide_features.append('PAM_%s_%s'%(i+1,nts[j]))
            for i in range(0,16):
                guide_features.append('plus_%s_%s'%(i+1,nts[j]))
        X_guide=pandas.DataFrame(data=training_seq,columns=guide_features)
        
    drop_features=['dataset','std','nr_guides','median','guideid','log2FC',"intergenic","No.","genename","coding_strand",'geneid',
                   "gene_biotype","gene_strand","gene_5","gene_3","genome_pos_5_end","genome_pos_3_end","guide_strand",
                   'sequence','PAM','sequence_30nt','gene_essentiality','off_target_90_100','off_target_80_90','off_target_70_80','off_target_60_70',
                   'CRISPRoff_score','spacer_self_fold','RNA_DNA_eng','DNA_DNA_opening']
    
    if feature_set=='deltaGB':
        drop_features=['std','nr_guides','median','guideid','log2FC',"intergenic","No.","genename","coding_strand",'geneid',
                       "gene_biotype","gene_strand","gene_5","gene_3","genome_pos_5_end","genome_pos_3_end","guide_strand",
                       'sequence','PAM','sequence_30nt','gene_essentiality','off_target_90_100','off_target_80_90','off_target_70_80','off_target_60_70',
                       'spacer_self_fold','RNA_DNA_eng','DNA_DNA_opening','MFE_hybrid_seed','MFE_homodimer_guide','MFE_hybrid_full','MFE_monomer_guide']
    
    if 'CAI' in choice:
        drop_features=drop_features+["distance_operon","distance_operon_perc","operon_downstream_genes","ess_gene_operon","gene_expression_min","gene_expression_max"]
    if split=='gene_dropdistance':
        drop_features+=["distance_start_codon","distance_start_codon_perc"]
    if 'intercept' not in choice:
        drop_features.append('intercept')
    if 'droppromoter' in choice:
        drop_features.append('if_promoter')
    
    for feature in drop_features:
        try:
            df=df.drop(feature,axis=1)
        except KeyError:  
            pass
    
    X=df.copy()
    gene_fea=['intercept','dataset',"gene_GC_content","distance_operon","distance_operon_perc","operon_downstream_genes","ess_gene_operon","gene_length","gene_expression_min","gene_expression_max",'CAI']
    for j in range(1,numbers_dataset):
        gene_fea.append('dataset_%s'%j)
    
    headers=list(X.columns.values)
    gene_features=[item for item in gene_fea if item in headers]
    X_gene=X[gene_features] 
    
    if feature_set !='pasteur':
        guide_features=[item for item in headers if item not in gene_fea]
        X_guide=np.c_[X[guide_features],sequence_encoded]
        nts=['A','T','C','G']
        for i in range(30):
            for j in range(len(nts)):
                guide_features.append('sequence_%s_%s'%(i+1,nts[j]))
        X_guide=pandas.DataFrame(data=X_guide,columns=guide_features)
        
    logging.info('Number of Guide features: %s'%len(guide_features))
    logging.info('Number of Gene features: %s'%len(gene_features))
    logging.info('Guide features: %s'%",".join(guide_features))
    logging.info('Gene features: %s'%",".join(gene_features))
    
    return X_gene,X_guide, y, gene_features,guide_features,guideids,clusters,medians,dataset_col

# ==================== DATA LOADING AND PREPROCESSING ====================

labels= ['E75 Rousset','E18 Cui','Wang']
rousset=pandas.read_csv(datasets[0],sep="\t")
rousset['dataset']=[0]*rousset.shape[0]
rousset = rousset.sample(frac=1,random_state=np.random.seed(111)).reset_index(drop=True)
rousset18=pandas.read_csv(datasets[1],sep="\t")
rousset18['dataset']=[1]*rousset18.shape[0]
rousset18 = rousset18.sample(frac=1,random_state=np.random.seed(111)).reset_index(drop=True)
wang=pandas.read_csv(datasets[2],sep="\t")
wang['dataset']=[2]*wang.shape[0]
wang = wang.sample(frac=1,random_state=np.random.seed(111)).reset_index(drop=True)
combined = pandas.concat([rousset, rousset18], ignore_index=True)
combined = pandas.concat([combined, wang], ignore_index=True)
combined = combined.sample(frac=1,random_state=np.random.seed(111)).reset_index(drop=True)
open(output_file_name + '/log.txt','a').write("Total number of guides in dataset %s: %s\n"% (datasets[0],rousset.shape[0]))
open(output_file_name + '/log.txt','a').write("Total number of guides in dataset %s: %s\n" % (datasets[1],rousset18.shape[0]))
open(output_file_name + '/log.txt','a').write("Total number of guides in dataset %s: %s\n" % (datasets[2],wang.shape[0]))
open(output_file_name + '/log.txt','a').write("Training dataset: %s\n"%training_set_list[tuple(training_sets)])

X_gene,X_guide, y, gene_features,guide_features,guideids,clusters,medians,dataset_col=DataFrame_input(combined)
open(output_file_name + '/log.txt','a').write("Number of clusters: %s\n" % len(set(clusters)))
open(output_file_name + '/log.txt','a').write("Done processing input: %s s\n\n"%round(time.time()-start,3))
X_df=pandas.DataFrame(data=np.c_[X_gene,X_guide,y,clusters,guideids,medians,dataset_col],columns=gene_features+guide_features+['log2FC','clusters','guideid','median','dataset'])
X_df = X_df.loc[:,~X_df.columns.duplicated()]
guideid_set=list(set(guideids)) 
dtypes=dict()
for feature in X_df.columns.values:
    if feature != 'clusters':
        dtypes.update({feature:float})
    if feature in ['genome_pos_5_end','genome_pos_3_end']:
        dtypes.update({feature:int})
X_df=X_df.astype(dtypes)
numeric_gene_features=[i for i in gene_features if 'dataset' not in i and i!='intercept']
categorical_gene_feature=[i for i in gene_features if 'dataset' in i or i =='intercept']
print(numeric_gene_features,categorical_gene_feature)
open(output_file_name + '/log.txt','a').write("Numeric gene features: %s \n"%numeric_gene_features)
open(output_file_name + '/log.txt','a').write("Categorical gene features: %s \n\n"%categorical_gene_feature)

# ==================== ESTIMATOR INITIALIZATION ====================

# Initialize default estimator based on model choice
if model=='autosklearn_rf':
    estimator=RandomForestRegressor(bootstrap=False, criterion='friedman_mse', max_depth=None, 
                    max_features=0.22442857329791677, max_leaf_nodes=None,
                    min_impurity_decrease=0.0, min_impurity_split=None,
                    min_samples_leaf=18, min_samples_split=16,
                    min_weight_fraction_leaf=0.0, n_estimators=512, n_jobs=1,
                    verbose=0, warm_start=False,random_state = np.random.seed(111))
else:
    # Default estimator for hyperopt and other cases
    estimator = RandomForestRegressor(criterion='friedman_mse', random_state=np.random.seed(111))

# ==================== K-FOLD CROSS-VALIDATION ====================

print(time.asctime(),'Start 10-fold CV...')    
iteration_predictions=defaultdict(list)
kf=sklearn.model_selection.KFold(n_splits=folds, shuffle=True, random_state=np.random.seed(random_seed))
iteration=0
if os.path.isdir(output_file_name+'/saved_model')==False:  
    os.mkdir(output_file_name+'/saved_model')

for train_index, test_index in kf.split(guideid_set):
    guide_train = np.array(guideid_set)[train_index]
    test_index = np.array(guideid_set)[test_index]
    training=True
    
    # Reset estimator for this fold (will be updated by hyperopt or loaded from saved model)
    current_estimator = estimator
    
    if saved_cv_models != None:
        filename = saved_cv_models+'/MERF_model_%s.sav'%iteration
        if os.path.isfile(filename)==True:
            mrf_lgbm=pickle.load(open(filename,'rb'))
            training=False
            current_estimator=mrf_lgbm.trained_fe_model
        else:
            print('Saved model not found. (Note, iteration number starts from 0)')
            if os.path.isfile(saved_cv_models+'/MERF_model_%s.txt'%iteration)==True:
                save_hyperparams=open(saved_cv_models+'/MERF_model_%s.txt'%iteration,'r')
                lines=save_hyperparams.readlines()
                for l in lines:
                    if 'Hyperopt estimated optimum' in l:
                        print('Saved hyperparameters found.')
                        save_hyperparams=l.strip().split("Hyperopt estimated optimum")[1].split(',')
                        params=dict()
                        for p in save_hyperparams:
                            p_name=p.split(":")[0].replace('{','').replace("'","").replace(" ","")
                            p_value=str(p.split(":")[1].replace("}","").replace(" ",""))
                            if p_value=='True':
                                p_value=True
                            elif p_value=='False':
                                p_value=False
                            elif p_name=='max_features':
                                p_value=float(p_value)
                            else:
                                p_value=int(p_value)
                            params.update({p_name:p_value})
                        print(params)
                        current_estimator=RandomForestRegressor(criterion='friedman_mse',random_state=np.random.seed(111),**params)
            training=True
    
    if training == True and model=='hyperopt':
        from hyperopt import hp, tpe, Trials
        import hyperopt
        from hyperopt.fmin import fmin    
        from hyperopt.early_stop import no_progress_loss
        
        space = {'bootstrap':hp.choice('bootstrap', [True,False]),
            'n_estimators': hyperopt.hp.choice('n_estimators', np.arange(50, 1000, 10)),
                 'max_features':hp.uniform('max_features', 0.0, 1.0),
                  'max_depth': hp.quniform('max_depth', 2, 30, 1),
                    'min_samples_leaf': hyperopt.hp.choice('min_samples_leaf', np.arange(1, 20, 1)),
                    'min_samples_split': hyperopt.hp.choice('min_samples_split', np.arange(2, 20, 1))}
        
        def objective_sklearn(params):
            int_types=['n_estimators','max_depth','min_samples_leaf','min_samples_split']
            params = convert_int_params(int_types, params)
            estimator_inner=RandomForestRegressor(criterion='friedman_mse',
                                            random_state=np.random.seed(111),**params)
            kf_inner=sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=np.random.seed(111))
            scores=list()
            for train_inner, test_inner in kf_inner.split(train_index):
                train_inner = np.array(guideid_set)[train_inner]
                test_inner = np.array(guideid_set)[test_inner]
                
                train_inner, val_inner = sklearn.model_selection.train_test_split(train_inner, test_size=test_size,random_state=np.random.seed(111))  
               
                train = X_df[X_df['guideid'].isin(train_inner)]
                train=train[train['dataset'].isin(training_sets)]
                y_train=train['log2FC']
                X_train=train[guide_features]
                Z_train=train[gene_features]
                clusters_train=train['clusters']
                
                val = X_df[X_df['guideid'].isin(val_inner)]
                val=val[val['dataset'].isin(training_sets)]
                y_val=val['log2FC']
                X_val=val[guide_features]
                Z_val=val[gene_features]
                clusters_val=val['clusters']
                if len(numeric_gene_features)>0:
                    scaler=StandardScaler()
                    Z_train=np.c_[scaler.fit_transform(Z_train[numeric_gene_features]),np.array(Z_train[categorical_gene_feature])]
                    Z_val=np.c_[scaler.transform(Z_val[numeric_gene_features]),np.array(Z_val[categorical_gene_feature])]
                
                test = X_df[X_df['guideid'].isin(test_inner)]
                y_test=test['log2FC']
                X_test=test[guide_features]
                clusters_test=test['clusters']
                mrf_inner = MERF(estimator_inner,max_iterations=10)
                mrf_inner.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)            
                d=defaultdict(list)
                d['log2FC']+=list(y_test)
                d['pred']+=list(mrf_inner.trained_fe_model.predict(X_test))
                d['clusters']+=list(clusters_test)
                d['dataset']+=list(test['dataset'])
                D=pandas.DataFrame.from_dict(d)
                for k in range(3):
                    D_dataset=D[D['dataset']==k]
                    for j in list(set(D_dataset['clusters'])):
                        D_gene=D_dataset[D_dataset['clusters']==j]
                        sr,_=spearmanr(D_gene['log2FC'],D_gene['pred']) 
                        scores.append(-sr)
            score=np.median(scores)
            result = {"loss": score, "params": params, 'status': hyperopt.STATUS_OK}
            return result

        def is_number(s):
            if s is None:
                return False
            try:
                float(s)
                return True
            except ValueError:
                return False

        def convert_int_params(names, params):
            for int_type in names:
                raw_val = params[int_type]
                if is_number(raw_val):
                    params[int_type] = int(raw_val)
            return params

        n_trials = 100
        trials = Trials()
        best = fmin(fn=objective_sklearn,
                    space=space,
                    algo=tpe.suggest,
                    max_evals=n_trials,
                    trials=trials,
                    early_stop_fn=no_progress_loss(5),
                    rstate=np.random.default_rng(111))
        idx = np.argmin(trials.losses())
        params = trials.trials[idx]["result"]["params"]
        
        # Set current_estimator with optimized hyperparameters
        current_estimator = RandomForestRegressor(criterion='friedman_mse',random_state=np.random.seed(111),**params)
        
        with open(output_file_name+"/trials.hyperopt", "wb") as f:
            pickle.dump(trials, f)
        trail_results=defaultdict(list)
        for i in list(trials.trials):
            trail_results['loss'].append(i["result"]['loss'])
            for p in list(params.keys()):
                trail_results[p].append(i["result"]['params'][p])
        trail_results=pandas.DataFrame.from_dict(trail_results)
        trail_results.to_csv(output_file_name+'/trail_results_%s.csv'%iteration,sep='\t',index=False)
        
        print("Hyperopt params:", params)
        open(output_file_name + '/log.txt','a').write("Outer fold {0}: Hyperopt estimated optimum {1}".format(iteration,params)+"\n\n")
    elif training==False:
        open(output_file_name+ '/log.txt','a').write("Estimator:"+str(current_estimator)+"\n\n\n")
    else:
        open(output_file_name+ '/log.txt','a').write("Estimator:"+str(current_estimator)+"\n\n\n")
    
    if training==True:
        guide_train, guide_val = sklearn.model_selection.train_test_split(guide_train, test_size=test_size,random_state=np.random.seed(random_seed))  
       
        train = X_df[X_df['guideid'].isin(guide_train)]
        train=train[train['dataset'].isin(training_sets)]
        y_train=train['log2FC']
        X_train=train[guide_features]
        Z_train=train[gene_features]
        clusters_train=train['clusters']
        
        val = X_df[X_df['guideid'].isin(guide_val)]
        val=val[val['dataset'].isin(training_sets)]
        y_val=val['log2FC']
        X_val=val[guide_features]
        Z_val=val[gene_features]
        clusters_val=val['clusters']
        if len(numeric_gene_features)>0:
            scaler=StandardScaler()
            Z_train=np.c_[scaler.fit_transform(Z_train[numeric_gene_features]),np.array(Z_train[categorical_gene_feature])]
            Z_val=np.c_[scaler.transform(Z_val[numeric_gene_features]),np.array(Z_val[categorical_gene_feature])]
        
        mrf_lgbm = MERF(current_estimator,max_iterations=15)
        mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)
        filename = output_file_name+'/saved_model/MERF_model_%s.sav'%iteration
        pickle.dump(mrf_lgbm, open(filename, 'wb'))
        
    test = X_df[X_df['guideid'].isin(test_index)]
    y_test=test['log2FC']
    X_test=test[guide_features]
    Z_test=test[gene_features]
    clusters_test=test['clusters']
    
    iteration_predictions['log2FC'].append(list(y_test))
    if feature_set=='pasteur':
        iteration_predictions['pred'].append(list(mrf_lgbm.trained_fe_model.predict(X_test).reshape(-1, 1).ravel()))
    else:   
        iteration_predictions['pred'].append(list(mrf_lgbm.trained_fe_model.predict(X_test)))
    iteration_predictions['iteration'].append(iteration)
    iteration_predictions['dataset'].append(list(test['dataset']))
    iteration_predictions['clusters'].append(list(test['clusters']))
    
    iteration+=1
    
iteration_predictions=pandas.DataFrame.from_dict(iteration_predictions)
iteration_predictions.to_csv(output_file_name+'/iteration_predictions.csv',sep='\t',index=False)
open(output_file_name + '/log.txt','a').write("\n\nDone 10-fold CV: %s s\n\n\n"%round(time.time()-start,3))

open(output_file_name + '/log.txt','a').write("Median Spearman correlation for all gRNAs of each gene: \n")
df=iteration_predictions.copy()
plot=defaultdict(list)
for i in list(df.index):
    d=defaultdict(list)
    d['log2FC']+=list(df['log2FC'][i])
    d['pred']+=list(df['pred'][i])
    d['clusters']+=list(df['clusters'][i])
    d['dataset']+=list(df['dataset'][i])
    D=pandas.DataFrame.from_dict(d)
    for k in range(3):
        D_dataset=D[D['dataset']==k]
        for j in list(set(D_dataset['clusters'])):
            D_gene=D_dataset[D_dataset['clusters']==j]
            sr,_=spearmanr(D_gene['log2FC'],D_gene['pred']) 
            plot['sr'].append(sr)
            plot['dataset'].append(k)
plot=pandas.DataFrame.from_dict(plot)
for k in range(3):
    p=plot[plot['dataset']==k]
    open(output_file_name + '/log.txt','a').write("%s (median/mean): %s / %s \n" % (labels[k],np.nanmedian(p['sr']),np.nanmean(p['sr'])))
open(output_file_name + '/log.txt','a').write("Mixed 3 datasets (median/mean): %s / %s \n\n\n" % (np.nanmedian(plot['sr']),np.nanmean(plot['sr'])))

# ==================== ADVANCED VISUALIZATIONS ====================

if enable_advanced_plots:
    print(time.asctime(), 'Generating advanced visualization plots...')
    
    # Learning curves (if available from training)
    if len(train_losses_iterations) > 0 and len(val_losses_iterations) > 0:
        try:
            plot_learning_curves(output_file_name, train_losses_iterations, val_losses_iterations)
        except Exception as e:
            logging.error(f"Learning curves plot failed: {str(e)}")
            print(f"Warning: Learning curves plot failed - {str(e)}")
    else:
        logging.info("Learning curves not available - no training data collected")
    
    # Prepare data for residual plots
    try:
        all_predictions = []
        all_actuals = []
        all_datasets = []
        
        for i in iteration_predictions.index:
            all_predictions.extend(iteration_predictions['pred'][i])
            all_actuals.extend(iteration_predictions['log2FC'][i])
            all_datasets.extend(iteration_predictions['dataset'][i])
        
        if len(all_predictions) > 0:
            plot_residuals(output_file_name, all_predictions, all_actuals, all_datasets, labels)
        else:
            logging.warning("No predictions available for residual plots")
    except Exception as e:
        logging.error(f"Residual plots failed: {str(e)}")
        print(f"Warning: Residual plots failed - {str(e)}")
    
    # Ablation study
    try:
        print(time.asctime(), 'Running ablation study (this may take a while)...')
        # Use a fresh default estimator for ablation study
        ablation_estimator = RandomForestRegressor(criterion='friedman_mse', 
                                                   n_estimators=100,
                                                   random_state=np.random.seed(111))
        
        perform_ablation_study(output_file_name, X_df, guide_features, gene_features,
                              training_sets, guideid_set, test_size, random_seed,
                              ablation_estimator, numeric_gene_features, categorical_gene_feature)
    except Exception as e:
        logging.error(f"Ablation study failed: {str(e)}")
        print(f"Warning: Ablation study failed - {str(e)}")
    
    # Cross-dataset heatmap
    try:
        print(time.asctime(), 'Generating cross-dataset generalization heatmap...')
        heatmap_estimator = RandomForestRegressor(criterion='friedman_mse',
                                                  n_estimators=100,
                                                  random_state=np.random.seed(111))
            
        plot_cross_dataset_heatmap(output_file_name, X_df, guide_features, gene_features,
                                  guideid_set, test_size, random_seed, heatmap_estimator,
                                  numeric_gene_features, categorical_gene_feature, labels)
    except Exception as e:
        logging.error(f"Cross-dataset heatmap failed: {str(e)}")
        print(f"Warning: Cross-dataset heatmap failed - {str(e)}")
    
    # Sequence similarity
    if LEVENSHTEIN_AVAILABLE:
        try:
            print(time.asctime(), 'Analyzing sequence similarity...')
            plot_sequence_similarity_histogram(output_file_name, X_df, guideid_set,
                                              test_size, random_seed)
        except Exception as e:
            logging.error(f"Sequence similarity analysis failed: {str(e)}")
            print(f"Warning: Sequence similarity analysis failed - {str(e)}")
    
    logging.info("Advanced plot generation completed")
    open(output_file_name + '/log.txt', 'a').write(
        "\nAdvanced visualization plots completed: %s s\n" % round(time.time()-start, 3))

print(time.asctime(),'Done.')     
open(output_file_name + '/log.txt','a').write("Execution Time: %s seconds\n" %('{:.2f}'.format(time.time()-start)))
print("\n" + "="*70)
print("MERF CRISPRi Analysis Complete!")
print("="*70)
print(f"Results saved to: {output_file_name}/")
print(f"Total execution time: {'{:.2f}'.format(time.time()-start)} seconds")
if enable_advanced_plots:
    print("\nAdvanced plots generated:")
    print("  - learning_curves.svg (if available)")
    print("  - residual_plots.svg")
    print("  - ablation_study.svg")
    print("  - cross_dataset_heatmap.svg")
    if LEVENSHTEIN_AVAILABLE:
        print("  - sequence_similarity_histogram.svg")
print("="*70)