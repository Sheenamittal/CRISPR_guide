import os
import numpy as np
import sys
import tensorflow.compat.v1 as tf
import pandas as pd
from os.path import exists

tf.disable_v2_behavior()  # Enable TensorFlow 1.x compatibility

np.set_printoptions(threshold=sys.maxsize)

# Set dataset path
path = '/dataset/'

# Model and parameters
TEST_NUM_SET = [0]
best_model_path_list = [
    "/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/Adapted_scripts_for_previous_scoring_function/DeepxCas9_weight"
]
length = 20  # Sequence length is 20

class Seq_deepCpf1(object):
    def __init__(self, filter_size, filter_num, node_1=80, node_2=40, l_rate=0.005):
        self.inputs = tf.placeholder(tf.float32, [None, 1, length, 4])
        self.targets = tf.placeholder(tf.float32, [None, 1])
        self.is_training = tf.placeholder(tf.bool)

        def create_new_conv_layer(input_data, num_input_channels, num_filters, filter_shape, pool_shape, name):
            conv_filt_shape = [filter_shape[0], filter_shape[1], num_input_channels, num_filters]
            weights = tf.Variable(tf.truncated_normal(conv_filt_shape, stddev=0.03), name=name + '_W')
            bias = tf.Variable(tf.truncated_normal([num_filters]), name=name + '_b')

            out_layer = tf.nn.conv2d(input_data, weights, [1, 1, 1, 1], padding='VALID')
            out_layer += bias
            out_layer = tf.layers.dropout(tf.nn.relu(out_layer), 0.3, self.is_training)

            ksize = [1, pool_shape[0], pool_shape[1], 1]
            strides = [1, 1, 2, 1]
            out_layer = tf.nn.avg_pool(out_layer, ksize=ksize, strides=strides, padding='SAME')
            return out_layer

        L_pool_0 = create_new_conv_layer(self.inputs, 4, filter_num[0], [1, filter_size[0]], [1, 2], name='conv1')
        L_pool_1 = create_new_conv_layer(self.inputs, 4, filter_num[1], [1, filter_size[1]], [1, 2], name='conv2')
        L_pool_2 = create_new_conv_layer(self.inputs, 4, filter_num[2], [1, filter_size[2]], [1, 2], name='conv3')

        with tf.variable_scope('Fully_Connected_Layer1'):
            layer_node_0 = int((length - filter_size[0]) / 2) + 1
            node_num_0 = layer_node_0 * filter_num[0]
            layer_node_1 = int((length - filter_size[1]) / 2) + 1
            node_num_1 = layer_node_1 * filter_num[1]
            layer_node_2 = int((length - filter_size[2]) / 2) + 1
            node_num_2 = layer_node_2 * filter_num[2]

            L_flatten = tf.concat(
                [tf.reshape(L_pool_0, [-1, node_num_0]),
                 tf.reshape(L_pool_1, [-1, node_num_1]),
                 tf.reshape(L_pool_2, [-1, node_num_2])], 1, name='concat')

            node_num = node_num_0 + node_num_1 + node_num_2
            W_fcl1 = tf.get_variable("W_fcl1", shape=[node_num, node_1])
            B_fcl1 = tf.get_variable("B_fcl1", shape=[node_1])
            L_fcl1 = tf.nn.relu(tf.nn.bias_add(tf.matmul(L_flatten, W_fcl1), B_fcl1))
            L_fcl1_drop = tf.layers.dropout(L_fcl1, 0.3, self.is_training)

        with tf.variable_scope('Fully_Connected_Layer2'):
            W_fcl2 = tf.get_variable("W_fcl2", shape=[node_1, node_2])
            B_fcl2 = tf.get_variable("B_fcl2", shape=[node_2])
            L_fcl2 = tf.nn.relu(tf.nn.bias_add(tf.matmul(L_fcl1_drop, W_fcl2), B_fcl2))
            L_fcl2_drop = tf.layers.dropout(L_fcl2, 0.3, self.is_training)

        with tf.variable_scope('Output_Layer'):
            W_out = tf.get_variable("W_out", shape=[node_2, 1])
            B_out = tf.get_variable("B_out", shape=[1])
            self.outputs = tf.nn.bias_add(tf.matmul(L_fcl2_drop, W_out), B_out)

        self.obj_loss = tf.reduce_mean(tf.square(self.targets - self.outputs))
        self.optimizer = tf.train.AdamOptimizer(l_rate).minimize(self.obj_loss)

def preprocess_seq(data):
    print("Start preprocessing the sequence (20 nucleotides)")
    DATA_X = np.zeros((len(data), 1, length, 4), dtype=int)

    for l, seq in enumerate(data):
        for i, nucleotide in enumerate(seq):
            if nucleotide in "Aa":
                DATA_X[l, 0, i, 0] = 1
            elif nucleotide in "Cc":
                DATA_X[l, 0, i, 1] = 1
            elif nucleotide in "Gg":
                DATA_X[l, 0, i, 2] = 1
            elif nucleotide in "Tt":
                DATA_X[l, 0, i, 3] = 1
            else:
                print(f"Non-ATGC character: {seq} {nucleotide}")
                sys.exit()
    print("Preprocessing complete")
    return DATA_X

def getseq():
    df = pd.read_csv(
        "/Users/sheenamittal/Desktop/work /My Projects/CRISPRi_guide_efficiency_bacteria-main/5_gRNA_design/output_fold/gRNAs.csv",
        sep='\t'
    )
    seq = df['gRNA sequence (20nt)'].tolist()
    return preprocess_seq(seq), seq

conf = tf.ConfigProto()
conf.gpu_options.allow_growth = True
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

best_model_list = [model[:-5] for model in os.listdir(best_model_path_list[0]) if "meta" in model]
TEST_X, TEST_X_nohot = getseq()

for index, best_model in enumerate(best_model_list):
    best_model_path = best_model_path_list[index]
    valuelist = best_model.split('-')

    # Convert values to proper types
    fulllist = []
    for value in valuelist:
        if value == 'True':
            value = True
        elif value == 'False':
            value = False
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass  # Keep as string if not convertible
        fulllist.append(value)

    print(f"Extracted values: {fulllist}")

    # Parameter extraction with robust handling
    try:
        # The first two elements are typically model identifiers
        if3d = fulllist[2] if len(fulllist) > 2 else False
        filter_size = [fulllist[3], fulllist[4], fulllist[5]] if len(fulllist) > 5 else [4, 6, 8]
        filter_num = [fulllist[6], fulllist[7], fulllist[8]] if len(fulllist) > 8 else [180, 150, 120]
        
        # Set default values for optional parameters
        l_rate = fulllist[9] if len(fulllist) > 9 else 0.001
        load_episode = fulllist[10] if len(fulllist) > 10 else 880
        node_1 = fulllist[11] if len(fulllist) > 11 else 120
        node_2 = fulllist[12] if len(fulllist) > 12 else 80
        
        print(f"Model parameters - Filter size: {filter_size}, Filter num: {filter_num}, "
              f"Learning rate: {l_rate}, Nodes: {node_1},{node_2}")

        tf.reset_default_graph()
        with tf.Session(config=conf) as sess:
            sess.run(tf.global_variables_initializer())
            model = Seq_deepCpf1(filter_size, filter_num, node_1, node_2, l_rate)
            saver = tf.train.Saver()
            saver.restore(sess, best_model_path + best_model)

            print(f"Testing model: {best_model}")
            
            # Add your testing logic here
            
    except Exception as e:
        print(f"Error processing model {best_model}: {str(e)}")
        continue