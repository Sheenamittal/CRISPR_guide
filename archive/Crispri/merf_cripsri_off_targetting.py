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
warnings.filterwarnings('ignore')
mpl.rcParams['figure.dpi'] = 400
mpl.rcParams['font.sans-serif']='Arial'
mpl.rcParams['font.size']=14
mpl.rcParams['legend.title_fontsize']=10
mpl.rcParams['legend.fontsize']=10
mpl.rcParams['xtick.labelsize']=12
mpl.rcParams['ytick.labelsize']=12
mpl.rcParams['xtick.labelsize']=12
mpl.rcParams['figure.figsize']=[5,5]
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
args = parser.parse_args()
training_sets=args.training
split=args.split
feature_set=args.feature_set
folds=args.folds
test_size=args.test_size
random_seed=args.random_seed
model=args.model
saved_cv_models=args.saved_cv_models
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
datasets=['./0_Datasets/E75_Rousset.csv','./0_Datasets/E18_Cui.csv','./0_Datasets/Wang_dataset.csv']
##for cluster
# datasets=['/vol/projects/yyu/crispri/CRISPRi-guide-efficiency-in-bacteria/0_Datasets/E75_Rousset.csv','/vol/projects/yyu/crispri/CRISPRi-guide-efficiency-in-bacteria/0_Datasets/E18_Cui.csv','/vol/projects/yyu/crispri/CRISPRi-guide-efficiency-in-bacteria/0_Datasets/Wang_dataset.csv']
training_set_list={tuple([0]): "E75 Rousset",tuple([1]): "E18 Cui",tuple([2]): "Wang", tuple([0,1]): "E75 Rousset & E18 Cui", tuple([0,2]): "E75 Rousset & Wang",  tuple([1,2]): "E18 Cui & Wang",tuple([0,1,2]): "all 3 datasets"}

logging_file= output_file_name+"/log.txt"
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(filename=logging_file,format='%(asctime)s - %(message)s', level=logging.INFO)


def self_encode(sequence):#one-hot encoding for single nucleotide features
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
    fasta_sequences = SeqIO.parse(open("./0_Datasets/NC_000913.3.fasta"),'fasta')    
    for fasta in fasta_sequences:  # input reference genome
        reference_fasta=fasta.seq 
    extended_seq=[]
    for i in df.index.values:
        if df["genome_pos_5_end"][i] > df["genome_pos_3_end"][i]:
            extended_seq.append(str(reference_fasta[df["genome_pos_3_end"][i]-1-after:df["genome_pos_5_end"][i]+before].reverse_complement()))
        else:
            extended_seq.append(str(reference_fasta[df["genome_pos_5_end"][i]-1-before:df["genome_pos_3_end"][i]+after]))
    return extended_seq

def encode_seqarr(seq,r):
    '''One hot encoding of the sequence. r specifies the position range.'''
    X = np.array(
            [encode(''.join([s[i] for i in r])) for s in seq]
        )
    X = X.reshape(X.shape[0], -1)
    return X

def hamming_distance(seq1, seq2):
    """Calculate Hamming distance between two sequences"""
    return sum(c1 != c2 for c1, c2 in zip(seq1, seq2))

def reverse_complement(seq):
    """Return reverse complement of DNA sequence"""
    complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}
    return ''.join([complement.get(base, base) for base in reversed(seq)])

def compute_offtarget_features(guide_seq, reference_genome, cds_regions=None):
    """
    Compute off-target features for a guide sequence
    
    Parameters:
    - guide_seq: 20nt guide sequence
    - reference_genome: full E. coli genome string
    - cds_regions: list of tuples (start, end) for coding sequences
    
    Returns dictionary with off-target metrics
    """
    guide_len = len(guide_seq)
    genome_len = len(reference_genome)
    
    # Initialize counters
    offtarget_m0 = 0  # perfect matches
    offtarget_m1 = 0  # 1 mismatch
    offtarget_m2 = 0  # 2 mismatches
    offtarget_in_cds = 0
    min_edit_distance = guide_len
    offtarget_positions = []
    
    # Search both forward and reverse complement
    guide_rc = reverse_complement(guide_seq)
    
    # Slide through genome
    for i in range(genome_len - guide_len + 1):
        genome_segment = reference_genome[i:i+guide_len]
        
        # Check forward strand
        dist_fwd = hamming_distance(guide_seq, genome_segment)
        # Check reverse strand
        dist_rev = hamming_distance(guide_rc, genome_segment)
        
        dist = min(dist_fwd, dist_rev)
        
        if dist <= 2:
            offtarget_positions.append((i, dist))
            if dist == 0:
                offtarget_m0 += 1
            elif dist == 1:
                offtarget_m1 += 1
            elif dist == 2:
                offtarget_m2 += 1
            
            min_edit_distance = min(min_edit_distance, dist)
            
            # Check if in CDS
            if cds_regions:
                for start, end in cds_regions:
                    if start <= i <= end:
                        offtarget_in_cds += 1
                        break
    
    # Compute weighted off-target score
    weighted_score = sum(1.0 / (1.0 + dist) for _, dist in offtarget_positions)
    
    # Is unique guide (no off-targets within 2 mismatches, excluding itself)
    is_unique = 1 if (offtarget_m0 == 1 and offtarget_m1 == 0 and offtarget_m2 == 0) else 0
    
    return {
        'offtarget_count_m0': offtarget_m0,
        'offtarget_count_m1': offtarget_m1,
        'offtarget_count_m2': offtarget_m2,
        'offtarget_in_CDS_count': offtarget_in_cds,
        'min_offtarget_edit_distance': min_edit_distance,
        'is_unique_guide': is_unique,
        'weighted_offtarget_score': weighted_score
    }

def load_genome_and_annotations():
    """Load E. coli reference genome and CDS annotations"""
    from Bio import SeqIO
    
    # Load genome
    fasta_path = "./0_Datasets/NC_000913.3.fasta"
    fasta_sequences = SeqIO.parse(open(fasta_path), 'fasta')
    for fasta in fasta_sequences:
        reference_genome = str(fasta.seq)
    
    # Parse CDS regions from GFF/GenBank if available
    # For now, return empty CDS list - can be enhanced later
    cds_regions = []
    
    logging.info(f"Loaded reference genome: {len(reference_genome)} bp")
    
    return reference_genome, cds_regions

def add_offtarget_features_to_dataframe(df, reference_genome, cds_regions):
    """
    Add off-target features to the dataframe
    """
    logging.info("Computing off-target features for all guides...")
    
    # Check if off-target features already exist
    offtarget_cols = ['offtarget_count_m0', 'offtarget_count_m1', 'offtarget_count_m2',
                      'offtarget_in_CDS_count', 'min_offtarget_edit_distance', 
                      'is_unique_guide', 'weighted_offtarget_score']
    
    if all(col in df.columns for col in offtarget_cols):
        logging.info("Off-target features already present in dataframe")
        return df
    
    # Initialize columns
    for col in offtarget_cols:
        df[col] = 0
    
    # Process each unique guide sequence
    unique_guides = df['sequence'].unique()
    guide_offtarget_cache = {}
    
    for idx, guide_seq in enumerate(unique_guides):
        if idx % 100 == 0:
            logging.info(f"Processing guide {idx+1}/{len(unique_guides)}")
        
        if len(guide_seq) >= 20:
            # Use first 20 nt as guide sequence
            guide_20nt = guide_seq[:20]
            
            # Compute off-target features
            offtarget_features = compute_offtarget_features(
                guide_20nt, reference_genome, cds_regions
            )
            
            guide_offtarget_cache[guide_seq] = offtarget_features
    
    # Assign features to dataframe
    for i in df.index:
        guide_seq = df.loc[i, 'sequence']
        if guide_seq in guide_offtarget_cache:
            features = guide_offtarget_cache[guide_seq]
            for col in offtarget_cols:
                df.at[i, col] = features[col]
    
    logging.info("Off-target feature computation completed")
    
    # Save dataframe with off-target features
    output_path = output_file_name + '/dataset_with_offtargets.tsv'
    df.to_csv(output_path, sep='\t', index=False)
    logging.info(f"Saved dataset with off-target features to {output_path}")
    
    return df

def DataFrame_input(df):
    ###keep guides for essential genes
    df=df[(df['gene_essentiality']==1)&(df['intergenic']==0)&(df['coding_strand']==1)] #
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
    
    #keep only genes with more than 5 guides from each dataset
    df=df[df['nr_guides']>=5]
    logging.info("Number of guides after filtering: %s \n" % df.shape[0])
    
    ### one hot encoded sequence features
    sequence_encoded=[]
    numbers_dataset=len(set(df['dataset']))
    for i in df.index:
        if 'CAI' in choice:
            try:
                df.at[i,'CAI']=float(cai['CAI'][df['geneid'][i]])
            except KeyError:
                df.at[i,'CAI']=0
        df.at[i,'geneid']=int(df['geneid'][i][1:])
        # df.at[i,'guideid']=guide_sequence_set.index(df['sequence'][i])
        sequence_encoded.append(self_encode(df['sequence_30nt'][i]))  
        df.at[i,'intercept']=1
        for dataset in range(1,numbers_dataset): #dummy encode the dataset feature
            if df['dataset'][i]==dataset:
                df.at[i,'dataset_%s'%dataset]=1
            else:
                df.at[i,'dataset_%s'%dataset]=0
    #define guideid based on chosen split method
    guideids=np.array(list(df['geneid']))
    clusters=list(df['geneid'])
    medians=np.array(df['median'])
    dataset_col=np.array(df['dataset'])
    #drop features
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
                   'sequence','PAM','sequence_30nt','gene_essentiality','off_target_90_100','off_target_80_90',	'off_target_70_80','off_target_60_70',
                   'CRISPRoff_score','spacer_self_fold','RNA_DNA_eng','DNA_DNA_opening']
    if feature_set=='deltaGB':
        drop_features=['std','nr_guides','median','guideid','log2FC',"intergenic","No.","genename","coding_strand",'geneid',
                       "gene_biotype","gene_strand","gene_5","gene_3","genome_pos_5_end","genome_pos_3_end","guide_strand",
                       'sequence','PAM','sequence_30nt','gene_essentiality','off_target_90_100','off_target_80_90',	'off_target_70_80','off_target_60_70',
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
    # dataframe for gene features (random-effect model)
    gene_fea=['intercept','dataset',"gene_GC_content","distance_operon","distance_operon_perc","operon_downstream_genes","ess_gene_operon","gene_length","gene_expression_min","gene_expression_max",'CAI']#
    for j in range(1,numbers_dataset): #dummy encode the dataset feature
        gene_fea.append('dataset_%s'%j)
    headers=list(X.columns.values)
    gene_features=[item for item in gene_fea if item in headers]

    X_gene=X[gene_features] 
    if feature_set !='pasteur':
        guide_features=[item for item in headers if item not in gene_fea]
        X_guide=np.c_[X[guide_features],sequence_encoded] #
        ###add one-hot encoded sequence features to headers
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

#data fusion
labels= ['E75 Rousset','E18 Cui','Wang'] #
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

# ADD OFF-TARGET FEATURES
logging.info("Loading reference genome and computing off-target features...")
reference_genome, cds_regions = load_genome_and_annotations()
combined = add_offtarget_features_to_dataframe(combined, reference_genome, cds_regions)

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
if model=='autosklearn_rf':
    #optimized RF model from auto-skelearn
    estimator=RandomForestRegressor(bootstrap=False, criterion='friedman_mse', max_depth=None, 
                    max_features=0.22442857329791677, max_leaf_nodes=None,
                    min_impurity_decrease=0.0, min_impurity_split=None,
                    min_samples_leaf=18, min_samples_split=16,
                    min_weight_fraction_leaf=0.0, n_estimators=512, n_jobs=1,
                    verbose=0, warm_start=False,random_state = np.random.seed(111))
#####################
# Tune hyperparameters on 5-CV of all samples (flat CV)
# Or import the selected hyperparameters
# Train the model with all samples and save
#####################
training=True
if saved_cv_models != None:
    try:  ### load the saved models 
        filename = saved_cv_models+'/CRISPRi_headers.sav'
        guide_features=pickle.load(open(filename,'rb'))
        filename = saved_cv_models+'/Merf_model.sav'
        mrf_lgbm=pickle.load(open(filename,'rb'))
        estimator=mrf_lgbm.trained_fe_model
        training=False
    except:
        training=True
if training:
    if model=='hyperopt':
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
            estimator=RandomForestRegressor(criterion='friedman_mse',
                                            random_state=np.random.seed(111),**params)
            #get the mean score of 5 folds
            kf=sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=np.random.seed(111))
            scores=list()
            for train_index, test_index in kf.split(guideid_set):##split the combined training set into train and test based on guideid
                guide_train = np.array(guideid_set)[train_index]
                test_index = np.array(guideid_set)[test_index]
               
                guide_train, guide_val = sklearn.model_selection.train_test_split(guide_train, test_size=test_size,random_state=np.random.seed(111))  
               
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
                
                ### keep the same test from 3 datasets
                test = X_df[X_df['guideid'].isin(test_index)]
                y_test=test['log2FC']
                X_test=test[guide_features]
                clusters_test=test['clusters']
                mrf_lgbm = MERF(estimator,max_iterations=10)
    
                mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)            
                # estimator.fit(X_train,y_train)
                d=defaultdict(list)
                d['log2FC']+=list(y_test)
                d['pred']+=list(mrf_lgbm.trained_fe_model.predict(X_test))
                # d['pred']+=list(estimator.predict(X_test))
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
        with open(output_file_name+"/trials.hyperopt", "wb") as f:
            pickle.dump(trials, f)
        trail_results=defaultdict(list)
        for i in list(trials.trials):
            trail_results['loss'].append(i["result"]['loss'])
            for p in list(params.keys()):
                trail_results[p].append(i["result"]['params'][p])
        trail_results=pandas.DataFrame.from_dict(trail_results)
        trail_results.to_csv(output_file_name+'/trail_results.csv',sep='\t',index=False)
        estimator=RandomForestRegressor( criterion='friedman_mse',random_state=np.random.seed(111),**params)
        open(output_file_name + '/log.txt','a').write("Hyperopt estimated optimum {}".format(params)+"\n\n")
    open( output_file_name+ '/log.txt','a').write("Estimator:"+str(estimator)+"\n\n\n")
    
    if os.path.isdir(output_file_name+'/saved_model')==False:  
        os.mkdir(output_file_name+'/saved_model')
    print(time.asctime(),'Start saving model...')    
    #save model trained with all guides
    filename = output_file_name+'/saved_model/CRISPRi_headers.sav'
    pickle.dump(guide_features, open(filename, 'wb'))
    filename = output_file_name+'/saved_model/Merf_model.sav'
    
    X_all=X_df[X_df['dataset'].isin(training_sets)][guide_features]
    guide_train, guide_val = sklearn.model_selection.train_test_split(guideid_set, test_size=test_size,random_state=np.random.seed(random_seed))  
    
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
    if choice=='pasteur':
        training_seq=find_target(train)
        training_seq=encode_seqarr(training_seq,list(range(34,41))+list(range(43,59)))
        X_train=training_seq.reshape(training_seq.shape[0],-1)
        training_seq=find_target(val)
        training_seq=encode_seqarr(training_seq,list(range(34,41))+list(range(43,59)))
        X_val=training_seq.reshape(training_seq.shape[0],-1)
    if training:
        mrf_lgbm = MERF(estimator,max_iterations=15)
        mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)
    pickle.dump(mrf_lgbm, open(filename, 'wb'))
    filename = output_file_name+'/saved_model/CRISPRi_model.sav'
    pickle.dump(mrf_lgbm.trained_fe_model, open(filename, 'wb')) 
    coef=pandas.DataFrame(mrf_lgbm.trained_b,index=mrf_lgbm.trained_b.index)
    coef.columns=gene_features
    coef.to_csv(output_file_name+"/saved_model/random_coef.csv",sep='\t',index=True)
    train_re = train.groupby("clusters").mean()
    train_re=train_re.loc[coef.index]
    if len(numeric_gene_features)>0:
        Z_train_re=np.c_[scaler.transform(train_re[numeric_gene_features]),np.array(train_re[categorical_gene_feature])]
    else:
        Z_train_re=np.array(train_re[categorical_gene_feature])
    effect=pandas.DataFrame(data=coef * Z_train_re,columns=gene_features)
    effect.to_csv(output_file_name+"/saved_model/random_effect.csv",sep='\t',index=True)
    open(output_file_name + '/log.txt','a').write("Done saving model: %s s\n"%round(time.time()-start,3))
       ## plotting 
    #random effect model predictions
    pred=np.sum(coef * Z_train_re,axis=1)
    for i in pred.index:
        train_gene=train[train['clusters']==i]
        for j in train_gene.index:
            train.at[j,'gene_pred']=pred[i]
    train_re['gene_pred']=pred
    
    ###feature importance for random effect model  
    plot=defaultdict(list)
    for i in coef.index:
        for feature in gene_features:
            # plot['dataset'].append(['E75 Rousset', 'E18 Cui', 'Wang'][int(i.split("_")[1])])
            plot['value'].append(coef[feature][i])
            plot['feature'].append(feature)
    
    sns.set_style("whitegrid")
    sns.boxplot(data=plot,x='value',y='feature',orient='h',showfliers=False,palette='Blues')
    plt.xlabel("Coefficient")
    plt.xticks(fontsize='small')
    plt.subplots_adjust(left=0.35)
    plt.savefig(output_file_name+'/Coef_random_effect_model.svg',dpi=400)
    # plt.show()
    plt.close()
    
    effect=pandas.DataFrame(data=coef * Z_train_re,columns=gene_features)
    plot=defaultdict(list)
    for i in effect.index:
        for feature in gene_features:
            # plot['dataset'].append(['E75 Rousset', 'E18 Cui', 'Wang'][int(i.split("_")[1])])
            plot['value'].append(effect[feature][i])
            plot['feature'].append(feature)
    
    sns.boxplot(data=plot,x='value',y='feature',orient='h',showfliers=False,palette='Blues')
    plt.xlabel("Feature effects")
    plt.xticks(fontsize='small')
    plt.subplots_adjust(left=0.35)
    plt.savefig(output_file_name+'/feature_effects_random_effect_model.svg',dpi=400)
    # plt.show()
    plt.close()
    
    
    #scatter plot of whole MERF model
    train['pred'] = mrf_lgbm.predict(X_train,Z_train,clusters_train) 
    markers=['x','D','s']
    sns.set_palette('Set2',len(set(training_sets)))
    plt.figure()
    for data in training_sets:
        train_dataset=train[train['dataset']==data]
        ax = sns.scatterplot(x=train_dataset['log2FC'], y=train_dataset['pred'], label=labels[data], marker=markers[data], alpha=0.5, edgecolor='white')
        plt.text(0.65,0.10-data*0.05,labels[data]+" Spearman R: {0}".format(round(spearmanr(train_dataset['log2FC'],train_dataset['pred'])[0],3)),transform=ax.transAxes,fontsize='x-small')
    plt.legend()
    plt.xlabel("Measured logFC")
    plt.ylabel("Predictions")   
    plt.savefig(output_file_name+"/merf.svg",dpi=400)
    # plt.show()
    plt.close()
    
    
    #scatter plots for random effect model and fixed-effect model (train)
    labels= ['E75 Rousset','E18 Cui','Wang']
    sns.set_style("whitegrid")
    plt.figure()
    for data in training_sets:
        median_dataset=train[train['dataset']==data]
        median_dataset=median_dataset.groupby('clusters').mean()
        ax = sns.scatterplot(x=median_dataset['median'], 
                     y=median_dataset['gene_pred'], 
                     label=labels[data], 
                     alpha=0.5, 
                     edgecolor='white')  # Use `edgecolor` instead of `edgecolors`

        plt.text(0.55,0.15-data*0.05,labels[data]+" Spearman R: {0}".format(round(spearmanr(median_dataset['median'],median_dataset['gene_pred'])[0],3)),transform=ax.transAxes,fontsize='small')
    plt.legend()
    plt.xlabel("Median logFC of gRNAs for each gene",fontsize=14)
    plt.ylabel("Predicted Random effects",fontsize=14)   
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title('Train')
    plt.savefig(output_file_name+"/random_median_train.svg",dpi=400)
    # plt.show()
    plt.close()
    
    plt.figure()
    for data in training_sets:
        train_dataset=train[train['dataset']==data]
        X_dataset=train_dataset[guide_features]
        ax = sns.scatterplot(x=train_dataset['log2FC'] - train_dataset['gene_pred'], 
                     y=mrf_lgbm.trained_fe_model.predict(X_dataset), 
                     label=labels[data], 
                     alpha=0.5)

        plt.text(0.55,0.15-data*0.05,labels[data]+" Spearman R: {0}".format(round(spearmanr(train_dataset['log2FC']-train_dataset['gene_pred'],mrf_lgbm.trained_fe_model.predict(train_dataset[guide_features]))[0],3)),transform=ax.transAxes,fontsize='small')
    plt.legend()
    plt.xlabel("Residual of logFC")
    plt.ylabel("Predicted Fixed effects")
    plt.title('Train')
    plt.savefig(output_file_name+"/fixed_train.svg",dpi=400)
    # plt.show()
    plt.close()
    
    # PLOT OFF-TARGET ANALYSIS
    logging.info("Generating off-target analysis plots...")
    
    # Histogram of off-target counts
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.hist(train['offtarget_count_m1'], bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Off-target count (1 mismatch)')
    plt.ylabel('Frequency')
    plt.title('Distribution of off-targets (m1)')
    
    plt.subplot(1, 3, 2)
    plt.hist(train['offtarget_count_m2'], bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Off-target count (2 mismatches)')
    plt.ylabel('Frequency')
    plt.title('Distribution of off-targets (m2)')
    
    plt.subplot(1, 3, 3)
    unique_counts = train['is_unique_guide'].value_counts()
    plt.bar(['Non-unique', 'Unique'], [unique_counts.get(0, 0), unique_counts.get(1, 0)])
    plt.ylabel('Number of guides')
    plt.title('Unique vs Non-unique guides')
    
    plt.tight_layout()
    plt.savefig(output_file_name+"/offtarget_distribution.svg", dpi=400)
    plt.close()
    
    # Boxplot: guide efficiency by unique vs non-unique
    plt.figure(figsize=(6, 6))
    train['guide_type'] = train['is_unique_guide'].apply(lambda x: 'Unique' if x == 1 else 'Non-unique')
    sns.boxplot(data=train, x='guide_type', y='log2FC', palette='Set2')
    plt.xlabel('Guide specificity')
    plt.ylabel('log2FC')
    plt.title('Guide efficiency: Unique vs Non-unique')
    plt.savefig(output_file_name+"/offtarget_efficiency_boxplot.svg", dpi=400)
    plt.close()
    
    # Correlation between off-target count and absolute log2FC
    plt.figure(figsize=(6, 6))
    train['abs_log2FC'] = np.abs(train['log2FC'])
    corr_m1, _ = spearmanr(train['offtarget_count_m1'], train['abs_log2FC'])
    corr_m2, _ = spearmanr(train['offtarget_count_m2'], train['abs_log2FC'])
    
    plt.scatter(train['offtarget_count_m2'], train['abs_log2FC'], alpha=0.3, s=10)
    plt.xlabel('Off-target count (≤2 mismatches)')
    plt.ylabel('|log2FC|')
    plt.title(f'Off-targets vs Guide Effect\nSpearman R = {corr_m2:.3f}')
    plt.savefig(output_file_name+"/offtarget_correlation.svg", dpi=400)
    plt.close()
    
    logging.info(f"Off-target correlation (m1): {corr_m1:.3f}")
    logging.info(f"Off-target correlation (m2): {corr_m2:.3f}")
    
    print(time.asctime(),'Start model interpretation...')    
    ##SHAP values for fixed-effect model
    import shap
    treexplainer = shap.TreeExplainer(mrf_lgbm.trained_fe_model)
    shap_values = treexplainer.shap_values(X_all,check_additivity=False)
    values=pandas.DataFrame({'shap_values':np.mean(np.absolute(shap_values),axis=0),'features':guide_features})
    values.to_csv(output_file_name+"/shap_value_mean.csv",index=False,sep='\t')
    open(output_file_name + '/log.txt','a').write("Done calculating SHAP values: %s s\n"%round(time.time()-start,3))
    shap.summary_plot(shap_values, X_all, plot_type="bar",show=False,color_bar=True,max_display=10)
    plt.subplots_adjust(left=0.35, top=0.95)
    plt.savefig(output_file_name+"/shap_value_bar.svg",dpi=400)
    plt.close()
    
    for i in [10,15,30]:
        shap.summary_plot(shap_values, X_all,show=False,max_display=i,alpha=0.05)
        plt.subplots_adjust(left=0.4, top=0.95,bottom=0.1)
        plt.yticks(fontsize='medium')
        plt.xticks(fontsize='medium')
        plt.savefig(output_file_name+"/shap_value_top%s.svg"%(i),dpi=400)
        plt.close()    
    
    
    ### dependence plot for the distance features
    fig,ax=plt.subplots(figsize=(6,6))
    shap.dependence_plot("distance_start_codon_perc", shap_values, X_all,feature_names=X_all.columns.values.tolist(),show=False,interaction_index="distance_start_codon",ax=ax,alpha=0.2)
    plt.gcf().axes[-1].set_aspect('auto')
    plt.gcf().axes[-1].set_box_aspect(30)
    plt.savefig(output_file_name+"/distance_start_codon_perc.svg",dpi=400)
    plt.close()
    
    fig,ax=plt.subplots(figsize=(6,6))
    shap.dependence_plot("distance_start_codon", shap_values, X_all,feature_names=X_all.columns.values.tolist(),show=False,interaction_index="distance_start_codon_perc",ax=ax,alpha=0.2)
    plt.savefig(output_file_name+"/distance_start_codon.svg",dpi=400)
    plt.close()
    
    if 'if_promoter' in X_all.columns.values.tolist():
        fig,ax=plt.subplots(figsize=(6,6))
        shap.dependence_plot("distance_start_codon_perc", shap_values, X_all,feature_names=X_all.columns.values.tolist(),show=False,interaction_index="if_promoter",ax=ax,alpha=0.3)
        plt.savefig(output_file_name+"/distance_start_codon_perc_promoter.svg",dpi=400)
        plt.close()
        
        fig,ax=plt.subplots(figsize=(6,6))
        shap.dependence_plot("distance_start_codon", shap_values, X_all,feature_names=X_all.columns.values.tolist(),show=False,interaction_index="if_promoter",ax=ax,alpha=0.3)
        plt.savefig(output_file_name+"/distance_start_codon_promoter.svg",dpi=400)
        plt.close()

print(time.asctime(),'Start 10-fold CV...')    
iteration_predictions=defaultdict(list)
kf=sklearn.model_selection.KFold(n_splits=folds, shuffle=True, random_state=np.random.seed(random_seed))
iteration=0
if os.path.isdir(output_file_name+'/saved_model')==False:  
    os.mkdir(output_file_name+'/saved_model')    
for train_index, test_index in kf.split(guideid_set):##split the combined training set into train and test based on guideid
    guide_train = np.array(guideid_set)[train_index]
    test_index = np.array(guideid_set)[test_index]
    training=True
    if saved_cv_models != None:  ### when saved optimized models are provided, the model is directly loaded for train-test
        filename = saved_cv_models+'/MERF_model_%s.sav'%iteration
        if os.path.isfile(filename)==True:
            mrf_lgbm=pickle.load(open(filename,'rb'))
            training=False
            estimator=mrf_lgbm.trained_fe_model
            # hyperopt_training=False
        else:
            print('Saved model not found. (Note, iteration number starts from 0)')
            if os.path.isfile(saved_cv_models+'/MERF_model_%s.txt'%iteration)==True:  ### alternatively, one can provide the saved hyperparameters in the log file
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
                        estimator=RandomForestRegressor( criterion='friedman_mse',random_state=np.random.seed(111),**params)
                        # print(estimator)
            training=True
    if training == True and model=='hyperopt':  ### If not, the the model needs to be optimized
        ### inner 5-CV fold for hyperopt tuning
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
            estimator=RandomForestRegressor(criterion='friedman_mse',
                                            random_state=np.random.seed(111),**params)
            #get the mean score of 5 folds
            kf=sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=np.random.seed(111))
            scores=list()
            for train_inner, test_inner in kf.split(train_index):##split the  training set into train and test based on train_index
                train_inner = np.array(guideid_set)[train_inner]
                test_inner = np.array(guideid_set)[test_inner] # this is for hyperparameter tunning
                
                ## this train and val is for MERF fitting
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
                
                ### evaluate the hyperparameter on the inner test set
                test = X_df[X_df['guideid'].isin(test_inner)]
                y_test=test['log2FC']
                X_test=test[guide_features]
                clusters_test=test['clusters']
                mrf_lgbm = MERF(estimator,max_iterations=10)
                mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)            
                d=defaultdict(list)
                d['log2FC']+=list(y_test)
                d['pred']+=list(mrf_lgbm.trained_fe_model.predict(X_test))
                # d['pred']+=list(estimator.predict(X_test))
                d['clusters']+=list(clusters_test)
                d['dataset']+=list(test['dataset'])
                D=pandas.DataFrame.from_dict(d)
                for k in range(3):
                    D_dataset=D[D['dataset']==k]
                    for j in list(set(D_dataset['clusters'])):
                        D_gene=D_dataset[D_dataset['clusters']==j]
                        sr,_=spearmanr(D_gene['log2FC'],D_gene['pred']) 
                        scores.append(-sr)
                # scores.append(-spearmanr(y_test,mrf_lgbm.predict(X_test, Z_test, clusters_test))[0])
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
        with open(output_file_name+"/trials.hyperopt", "wb") as f:
            pickle.dump(trials, f)
        trail_results=defaultdict(list)
        for i in list(trials.trials):
            trail_results['loss'].append(i["result"]['loss'])
            for p in list(params.keys()):
                trail_results[p].append(i["result"]['params'][p])
        trail_results=pandas.DataFrame.from_dict(trail_results)
        trail_results.to_csv(output_file_name+'/trail_results_%s.csv'%iteration,sep='\t',index=False)
        mrf_lgbm = MERF(estimator,max_iterations=10)
        print(params)
        estimator=RandomForestRegressor( criterion='friedman_mse',random_state=np.random.seed(111),**params)
        open(output_file_name + '/log.txt','a').write("Outer fold {0}: Hyperopt estimated optimum {1}".format(iteration,params)+"\n\n")
    elif training==False:
        open( output_file_name+ '/log.txt','a').write("Estimator:"+str(estimator)+"\n\n\n")
    else:
        open( output_file_name+ '/log.txt','a').write("Estimator:"+str(estimator)+"\n\n\n")
    if training==True: # if there is no saved trained models
        ## after tunning hyperparamters on the inner CV, with the tuned hyperparameter, train the model on the outer split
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
        mrf_lgbm = MERF(estimator,max_iterations=15)
        mrf_lgbm.fit(X_train, Z_train, clusters_train, y_train,X_val, Z_val, clusters_val, y_val)
        filename = output_file_name+'/saved_model/MERF_model_%s.sav'%iteration
        pickle.dump(mrf_lgbm, open(filename, 'wb')) ## save the model from each iteration
        
        
    ### keep the same test from 3 datasets
    test = X_df[X_df['guideid'].isin(test_index)]
    y_test=test['log2FC']
    X_test=test[guide_features]
    Z_test=test[gene_features]
    clusters_test=test['clusters']
    iteration+=1
    iteration_predictions['log2FC'].append(list(y_test))
    if feature_set=='pasteur':
        iteration_predictions['pred'].append(list(mrf_lgbm.trained_fe_model.predict(X_test).reshape(-1, 1).ravel()))
    else:   
        iteration_predictions['pred'].append(list(mrf_lgbm.trained_fe_model.predict(X_test)))
    iteration_predictions['iteration'].append(iteration)
    iteration_predictions['dataset'].append(list(test['dataset']))
    iteration_predictions['clusters'].append(list(test['clusters']))
    
iteration_predictions=pandas.DataFrame.from_dict(iteration_predictions)
iteration_predictions.to_csv(output_file_name+'/iteration_predictions.csv',sep='\t',index=False)
open(output_file_name + '/log.txt','a').write("\n\nDone 10-fold CV: %s s\n\n\n"%round(time.time()-start,3))

open(output_file_name + '/log.txt','a').write("Median Spearman correlation for all gRNAs of each gene: \n")
labels= ['E75 Rousset','E18 Cui','Wang']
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


print(time.asctime(),'Done.')     
open(output_file_name + '/log.txt','a').write("Execution Time: %s seconds\n" %('{:.2f}'.format(time.time()-start)))