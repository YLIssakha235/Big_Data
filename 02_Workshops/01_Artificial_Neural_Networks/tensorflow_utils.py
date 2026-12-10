# code utile pour tout le projet
# Vincent All CELL
import io
from multiprocessing.dummy import Array
from typing import Callable
import sklearn
import sklearn.metrics
import itertools
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import matplotlib.pyplot as plt
import numpy as np
import random
import datetime
from typing import Sequence, Callable # for typing function
import pandas as pd
import seaborn as sns
import logging

# logging.basicConfig(filename="logs/err.log",
#                         filemode='a',
#                         format='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
#                         datefmt='%H:%M:%S',
#                         level=logging.DEBUG)


def get_images_labels_from_batch_dataset(batch_dataset):
    """
    unbatch the dataset and gives data
    
    """
    unbatch_test_set = batch_dataset.unbatch()
    t_images = []
    t_labels = []
    for x,y in unbatch_test_set.as_numpy_iterator():
        t_images.append(x)
        t_labels.append(y)
    return t_images, t_labels


def array_map(x, f):
    return np.array(list(map(f, x)))

# source https://www.tensorflow.org/tensorboard/image_summaries
def plot_to_image(figure):
    """Converts the matplotlib plot specified by 'figure' to a PNG image and
    returns it. The supplied figure is closed and inaccessible after this call."""
    # Save the plot to a PNG in memory.
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    # Closing the figure prevents it from being displayed directly inside
    # the notebook.
    plt.close(figure)
    buf.seek(0)
    # Convert PNG buffer to TF image
    image = tf.image.decode_png(buf.getvalue(), channels=4)
    # Add the batch dimension
    image = tf.expand_dims(image, 0)
    return image

# TENSORBOARD callback

def tf_createCheckpointCallback(
    checkpoint_path,
    monitor='val_loss',
    mode='min', 
    save_freq='epoch',
    save_weights_only=True,
    save_best_only=True,
    verbose=1, **kwargs):
    ### Checkpoint cb
    # checkpoint_path = os.path.join(checkpoint_root_path, "cp_"+model_name+"/weights-epoch-{epoch:02d}-{val_loss:.3f}.hdf5")
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if not os.path.exists(checkpoint_dir):
        os.mkdir(checkpoint_dir )

    # Create a callback that saves the model's weights
    return tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor=monitor,
        mode=mode, 
        save_freq=save_freq,
        save_weights_only=save_weights_only,
        save_best_only=save_best_only,
        verbose=verbose, **kwargs)

def tf_createTensorboardCallback(model_name, log_dir="logs/fit/"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+"_UNK", 
        histogram_freq=1, 
        write_graph=True,
        write_images=True, 
        update_freq='epoch',
        profile_batch=0, 
        embeddings_freq=0, **kwargs):
        
    return tf.keras.callbacks.TensorBoard(log_dir=log_dir, 
        histogram_freq=histogram_freq, 
        write_graph=write_graph,
        write_images=write_images, 
        update_freq=update_freq,
        profile_batch=profile_batch, 
        embeddings_freq=embeddings_freq, **kwargs)



class ConfusionMatrixCallback(keras.callbacks.Callback):
    def __init__(self, x_test, y_test=None, class_names=None, plot_label_type=None, file_writer_cm = tf.summary.create_file_writer('logs/cm'), show_zero_label=False):
        """
        tansorboard callback for plotting confusion matrix
        
        Parameters
        ----------
        x_test: tensor of data to test
            data for computing confusion matrix

        y_test: Array of shape (N, 1)
            label of data
        
        plot_label_type : {'cm', 'cm_norm', 'cm_first', 'cm_norm_first'} (default 'cm')
            define which label to display
            'cm': confusion matrix integer values
            'cm_norm': confusion matrix normalized value values
            'cm_first': confusion matrix integer values as main and normalized values as secondary
            'cm_norm_first': confusion matrix normalized values as main and normalized values as secondary
        
        Returns
        -------
        
        See Also
        --------
        
        
        Notes
        -----
        
        Examples
        --------
        >>>
        """
        self.x_test = x_test
        self.y_test = y_test
        self.class_names = class_names #if class_names is not None else np.unique(y_test)
        self.file_writer_cm = file_writer_cm
        self.plot_label_type = plot_label_type or 'cm'
        self.show_zero_label=show_zero_label
        if self.plot_label_type not in ['cm', 'cm_norm', 'cm_first', 'cm_norm_first']:
            self.plot_label_type = 'cm'
        self.normalize = 'true' if self.plot_label_type != 'cm' else None
        


    def on_epoch_end(self, epoch, logs=None):
        #return super().on_epoch_end(epoch, logs=logs)
        # y_pred_onehot = self.model.predict(self.x_test)
        # y_pred = np.argmax(y_pred_onehot, axis=1)
        # # Calculate the confusion matrix.
        # cm = sklearn.metrics.confusion_matrix(self.y_test, y_pred)
        # cm_norm = sklearn.metrics.confusion_matrix(self.y_test, y_pred, normalize='true')
        # cm_norm = np.round(cm_norm, decimals=2)
        # cm_main, cm_secondary = getConfusionMatrixMainSecondary(cm, cm_norm, self.plot_label_type)
        try:
            _, _, _, _, figure = model_to_confusion_matrix(self.model, self.x_test,self.y_test,self.class_names, normalize=self.normalize, plotIt=True, plot_label_type=self.plot_label_type, show_zero_label=self.show_zero_label)
            # Log the confusion matrix as an image summary.
            cm_image = plot_to_image(figure)
        except BaseException as err:
            logging.error(f"file_writer_cm error {err=}, {type(err)=}")

        # Log the confusion matrix as an image summary.
        with self.file_writer_cm.as_default():
            try:
                tf.summary.image("Confusion Matrix", cm_image, step=epoch)
                self.file_writer_cm.flush()
            except BaseException as err:
                logging.error(f"file_writer_cm error {err=}, {type(err)=}")
                print(f"file_writer_cm error {err=}, {type(err)=}")
            
checkpoint_root_path = "checkpoint"
checkpoint_weights_best_name = "weights-best.hdf5"
def getBestWeightsPath(model_name):
    return os.path.join(checkpoint_root_path, "cp_"+model_name, f"{checkpoint_weights_best_name}")

#TODO revoir x_test et y_test
def tf_getDefaultCallbacks(x_test, y_test, model_name:str, class_names:Sequence[str]=None, early_stopping_patience:int = 50) -> Sequence[Callable]:
    """
    Returns the 3 defaults callback in that order
    (checkpoint_callback, best_checkpoint_callback, tensorboard_callback, confusionMatrix_callback, early_callback)
    
    Parameters
    ----------
        x_test: array of shape (N, ...)

        y_test: array of (N,1) 
        model_name: string, 
        class_names=None, 
        early_stopping_patience = 50
    
    Returns
    -------
    [checkpoint_callback, best_checkpoint_callback, tensorboard_callback, confusionMatrix_callback, early_callback]

    See Also
    --------
    
    
    Notes
    -----
    
    Examples
    --------
    >>>
    """
    if model_name is None:
        model_name = datetime.datetime.now().strftime("model_%Y.%m.%d-%H.%M.%S")
    ### Checkpoint cb
    # Create a callback that saves the model's weights
    
    checkpoint_path = os.path.join(checkpoint_root_path, "cp_"+model_name+"/weights-epoch-{epoch:02d}-{val_loss:.3f}.hdf5")
    checkpoint_callback = tf_createCheckpointCallback(checkpoint_path)

    checkpoint_path = os.path.join(checkpoint_root_path, "cp_"+model_name+f"/{checkpoint_weights_best_name}")
    best_checkpoint_callback = tf_createCheckpointCallback(
        checkpoint_path,
        monitor='val_loss',
        mode='min', 
        save_freq='epoch',
        save_weights_only=True,
        save_best_only=True,
        verbose=0 )

    #TODO reprendre ici
    tensorboard_path = "logs/fit/"
    log_dir = os.path.join(tensorboard_path, datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+"_"+model_name)
    tensorboard_callback = tf_createTensorboardCallback(model_name, log_dir=log_dir)

    # X_test = np.concatenate([x for x, y in test_set], axis=0)
    # y_test = np.concatenate([y for x, y in test_set], axis=0)
    # confusion matrix callback
    # x_test, y_test = ds_oad["val"]["data_windowed"], ds_oad["val"]["label"]
    confusionMatrix_callback = ConfusionMatrixCallback(x_test, y_test, class_names, plot_label_type='cm_norm_first', show_zero_label=False, file_writer_cm = tf.summary.create_file_writer(os.path.join(log_dir , 'cm')))

    # Early stopping callback
    early_callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=early_stopping_patience,
        verbose=1,
        mode="auto",
        baseline=None,
        restore_best_weights=False
    )

    return checkpoint_callback, best_checkpoint_callback, tensorboard_callback, confusionMatrix_callback, early_callback


# à placer dans utils dlu Deep Learning Utils
import os
import random
import shutil

def getVerbosePrint(verbose):
    """
    return a verbose function to use
    """
    return print if verbose else lambda *a, **k: None

def os_listfolder(path, fullPath=False):
    res = [f for f in os.listdir(path) if os.path.isdir(os.path.join(path,f))]
    if fullPath:
        return [os.path.join(path, f) for f in res]
    return res

def os_listfile(path, fullPath=False):
    res = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path,f))]
    if fullPath:
        return [os.path.join(path, f) for f in res]
    return res

def splitImageFolder(pathFrom, pathTo, percent=0, shuffle = True):
    if percent == 0:
        print("NO data to put in test folder")
        return
    

    folders = os_listfolder(pathFrom)
    print(folders)
    
    #create folder architecture
    for f in folders:
        path = os.path.join(pathTo, f)
        print(f"create {path}")
        os.makedirs(path, exist_ok=True)
    
    # for each folder move files in it
    for f in folders:
        folderFrom = os.path.join(pathFrom, f)
        folderTo = os.path.join(pathTo, f)

        # list file from
        filesFrom = os_listfile(folderFrom)
        # shuffle
        if shuffle:
            random.shuffle(filesFrom)

        # keep only percent files
        len_filesFrom = len(filesFrom)
        filesFrom = filesFrom[0:min(len_filesFrom, int(percent*len_filesFrom))]
        print("move file\n", filesFrom)
        # move
        for file in filesFrom:
            shutil.move(os.path.join(folderFrom, file), os.path.join(folderTo, file))

def sequence_time_series(np_data, window_size=1, step=1):
    # this code to be able to sequence with tensor where time series is on another dimension and not the first one 
    # res = None
    # for i in np.arange(0, np_data.shape[0]-window_size, window_size):
    #     if res is None:
    #         # initialize res array
    #         res = np.array(np_data[i:i+window_size])
    #         print(res.shape)
    #     else:
    #         resnew = np.array(np_data[i:i+window_size])
    #         print(resnew.shape)
    #         res = np.vstack((res, resnew))
    #         print(res.shape)
    # return res
    res = []
    for i in np.arange(0, np_data.shape[0]-window_size+1, step):
        res.append(np_data[i:i+window_size])
        # if res is None:
        #     # initialize res array
        #     res = np.array(np_data[i:i+window_size])
        #     print(res.shape)
        # else:
        #     resnew = np.array(np_data[i:i+window_size])
        #     print(resnew.shape)
        #     res = np.vstack((res, resnew))
        #     print(res.shape)
    return np.array(res)

def shuffle_several_array(*arrays: object, seed=None):
    """
    All arrays must have same first dimension
    
    Parameters
    ----------
    arrays_to_shuffle : array of array of different dimension

    
    Returns
    -------
    the shuffled array with same shuffled_index
    
    Examples
    --------
    >>>a = np.array([[1,2],[10,20.],[100,200]])
    >>>b = np.array([1000,2000,3000])
    >>>s_a,s_b = shuffle_several_array(a,b, seed=100)

    Other examples:
    >>>num_classes = 8
    >>>batch = 3
    >>>ws = 5
    >>>data = np.random.randint(3,100,size= (batch,ws,3))
    >>>label = np.random.randint(0, num_classes, size=(batch,1))
    >>># dlu.shuffle_several_array()
    >>>print(data)
    >>>print(label)
    >>>data_s, label_s = dlu.shuffle_several_array(data, label)
    >>>print(data_s)
    >>>print(label_s)

    """
    np.random.seed(seed)
    shuffle_index = np.random.permutation(len(arrays[0]))
    len_first_array = len(arrays[0])
    res =()
    for arr in arrays:
        if len(arr) != len_first_array:
            raise Exception(f"array is of length of {len(arr)} != from first array length = {len_first_array}")
        res = res+(arr[shuffle_index],)
    return res

# récupérer les données de manière bien réparties 80, 20 et mélanger
def split_by_unique_label_values(data, label, dataset="train", split=1, seed=None, shuffle=False):
    """
    
    """
    random.seed(seed)
    values, counts = np.unique(label, return_counts=True)
    res_data = None
    res_label = None
    for val in values:

        fil = (label == val)
        if fil.ndim > 1:
            fil = np.squeeze(fil, axis=1)
        #fil = np.squeeze(fil, axis=1)
        # filter data
        data_fil = data[fil]
        label_fil = label[fil]
        len_fil = len(label_fil)

        if len(data_fil) != len(label_fil):
            raise Exception(f'data_filtered {len(data_fil)} and label_filtered {len(label_fil)} do not have same length')
        # init kept index keep only a part
        kept_index = np.arange(len_fil)
        if shuffle:
            random.shuffle(kept_index)

        # keep begin or end of dataset according type of dataset
        if dataset == "train":
            kept_index = kept_index[0:int(split*len_fil)]
        elif dataset == "validation":
            kept_index = kept_index[int(split*len_fil):len_fil]
        
        # append to final result
        if res_data is None:
            res_data = data_fil[kept_index]
        else:
            res_data = np.vstack((res_data, data_fil[kept_index]))
        
        if res_label is None:
            res_label = label_fil[kept_index]
        else:
            res_label = np.append(res_label, label_fil[kept_index])
    return res_data, res_label

def test_split_by_unique_label_values(split=0.75, seed=18, shuffle=True):
    data_full = np.arange(12*2*3).reshape((12,2,3))
    
    label_full = np.array([0,0,1,0,2, 2,1,1,3,3, 0,0])
    data_train, label_train = split_by_unique_label_values(data_full, label_full, dataset="train", split=split, seed=seed, shuffle=shuffle)
    data_test, label_test = split_by_unique_label_values(data_full, label_full, dataset="validation", split=split, seed=seed, shuffle=shuffle)

    print("data_full",data_full.shape, label_full.shape)
    tupleDataLabel(data_full, label_full)


    print("\ndata_train",data_train.shape, label_train.shape)
    tupleDataLabel(data_train, label_train)

    print("\ndata_test",data_test.shape, label_test.shape)
    tupleDataLabel(data_test, label_test)

def tupleDataLabel(data, label, printIt=True):
    if len(data) != len(label):
        raise Exception('data and label do not have same length')
    
    res = []
    for i in np.arange(len(label)):
        res.append((data[i], label[i]))
        if printIt:
            print(data[i], label[i])
    return res

def getConfusionMatrixMainSecondary(cm, cm_norm, plot_label_type=None):
    """
    
    Parameters
    ----------

    plot_label_type : {'cm', 'cm_norm', 'cm_first', 'cm_norm_first'} (default 'cm')
            define which label to display
            'cm': confusion matrix integer values
            'cm_norm': confusion matrix normalized value values
            'cm_first': confusion matrix integer values as main and normalized values as secondary
            'cm_norm_first': confusion matrix normalized values as main and normalized values as secondary
    
    Returns
    -------
    (cm_main, cm_secondary) according to the configuration of ``plot_label_type``
        'cm': returns (cm, None)
        'cm_norm': returns (cm_norm, None)
        'cm_first': returns (cm, cm_norm)
        'cm_norm_first': returns (cm_norm, cm)
    
    """
    if plot_label_type not in ['cm', 'cm_norm', 'cm_first', 'cm_norm_first']:
            plot_label_type = 'cm'
    cm_main = cm
    cm_secondary = None
    if plot_label_type == 'cm_norm':
        cm_main = cm_norm
        cm_secondary = None
    elif plot_label_type == 'cm_first':
        cm_main = cm
        cm_secondary = cm_norm
    elif plot_label_type == 'cm_norm_first':
        cm_main = cm_norm
        cm_secondary = cm
    return cm_main, cm_secondary

def model_to_confusion_matrix(model, dataset, y_test=None, class_names=None, normalize='true', plotIt = True, figsize=(10, 10), plot_label_type=None, show_zero_label=False, title_suffix=None):
    """
    Compute the confusion matrix and draw it
    Parameters
    ----------
    model : tensorflow trained model

    dataset : a dataset to parse for testing or a x_train array-like of shape (n_samples, ... , ...) 
        Data values.

    y_test : array-like of shape (n_samples,)
        Ground truth data values

    class_names : array-like of shape (n_classes), default=None
        List of labels to index the matrix. This may be used to reorder
        or select a subset of labels.
        If ``None`` is given, those that appear at least once
        in ``y_test`` are used in sorted order.

    normalize : {'true', 'pred', 'all'}, default='true'
        Normalizes confusion matrix over the true (rows), predicted (columns)
        conditions or all the population. If None, confusion matrix will not be
        normalized.
    
    plot_label_type : {'cm', 'cm_norm', 'cm_first', 'cm_norm_first'} (default 'cm')
            define which label to display
            'cm': confusion matrix integer values
            'cm_norm': confusion matrix normalized value values
            'cm_first': confusion matrix integer values as main and normalized values as secondary
            'cm_norm_first': confusion matrix normalized values as main and normalized values as secondary

    Returns
    -----------
    cm, y_pred, y_pred_onehot, cm_norm, figure
    """
    y_pred = np.array([], int)
    y_true = np.array([], int)
    if y_test is not None:
        # dataset given is x_test, y_test (a small one)
        y_pred_onehot = model.predict(dataset)
        y_pred = np.argmax(y_pred_onehot, axis=1)
        y_true = y_test
    else:
        # a dataset is given with mini-batch, therefore we have data and labels in a tensorflow dataset
        for x, y in dataset:
            y_pred_onehot = model.predict(x)
            y_pred = np.append(y_pred, np.argmax(y_pred_onehot, axis=1))
            y_true = np.append(y_true, y)
            
    if class_names is None:
        _, count = np.unique(y_true, return_counts=True)
        class_names = array_map(np.arange(len(count)), lambda x: f"{x}")

    cm_norm = None
    figure = None 
    # if y_true.ndim > 1:
    #     y_true = y_true.squeeze()

    # if y_pred.ndim > 1:
    #     y_pred = y_pred.squeeze()

    # index of class that appears in Confusion Matrix
    # ex: [ 0,  1,  2,  3,  4,  5, ____ 7,  8, ____ 10]
    idx = np.unique(np.concatenate((y_true, y_pred)))
    #TODO see https://www.codegrepper.com/code-examples/python/confusion+matrix+shape
    # to manage confusion matrix with y_true without all labels
    cm = sklearn.metrics.confusion_matrix(y_true, y_pred)

    acc = sklearn.metrics.accuracy_score(y_true, y_pred)
    # compute normalzed confusion matrix if specified
    if normalize is not None:
        cm_norm = sklearn.metrics.confusion_matrix(y_true, y_pred, normalize=normalize)
        cm_norm = np.round(cm_norm, decimals=2)
        # print("cm_norm", cm_norm)
    if plotIt:
        # type of plot
        cm_main, cm_secondary = getConfusionMatrixMainSecondary(cm, cm_norm, plot_label_type)
        # Log the confusion matrix as an image summary.
        filtered_class_names = np.array(class_names)[idx].tolist()
        # figure = plot_confusion_matrix(cm_main, class_names=filtered_class_names, cm_secondary=cm_secondary, figsize=figsize, accuracy_score=acc, show_zero_label=show_zero_label, title_suffix=title_suffix)
        figure = plot_cm(y_true, y_pred, class_names=class_names, accuracy_score=acc, title_suffix=title_suffix)
    # cm, y_pred, y_pred_onehot, (optional: cm_norm, figure)
    return cm, y_pred, y_pred_onehot, cm_norm, figure 



def plot_cm(y_true, y_pred, labels = None, figsize=(10,10), class_names = None, accuracy_score=None, title_suffix=None):
    """
    Plot a confusion matrix by giving y_true and y_pred
    
    Parameters
    ----------
    param1 : file, str, or pathlib.Path
    
    Returns
    -------
    
    See Also
    --------
    savez : Save several arrays into a ``.npz`` archive
    savetxt, load
    
    Notes
    -----
    
    Examples
    --------
    >>>
    """
    
    # cm = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=labels) #labels sert à filtrer les données sur lesquels faire la matrice de confusion
    cm = sklearn.metrics.confusion_matrix(y_true, y_pred)

    cm_sum = np.sum(cm, axis=1, keepdims=True)
    cm_perc = cm / cm_sum.astype(float) * 100
    annot = np.empty_like(cm).astype(str)
    nrows, ncols = cm.shape
    for i in range(nrows):
        for j in range(ncols):
            c = cm[i, j]
            p = cm_perc[i, j]
            if i == j:
                s = cm_sum[i, 0]
                annot[i, j] = '%.1f%%\n%d/%d' % (p, c, s)
            elif c == 0:
                annot[i, j] = ''
            else:
                annot[i, j] = '%.1f%%\n%d' % (p, c)
    cm = pd.DataFrame(cm, index=np.unique(y_true), columns=np.unique(y_true))
    cm.index.name = 'Actual'
    cm.columns.name = 'Predicted'
    fig, ax = plt.subplots(figsize=figsize)

    str_title = "Confusion matrix"
    if accuracy_score is not None:
        str_title = str_title + f" acc:{np.round(accuracy_score*100, decimals=3)}%"
    if title_suffix is not None:
        str_title = str_title + " - "+title_suffix
    ax.set_title(str_title)

    if class_names is not None:
        sns.heatmap(cm, cmap= "Blues", annot=annot, fmt='', ax=ax, xticklabels=class_names, yticklabels=class_names)
    return fig

def plot_confusion_matrix(cm_main, class_names, cm_secondary = None, figsize=(8, 8), treshold=None, cmap=plt.cm.Blues, show_label=True, show_zero_label=True, accuracy_score=None, title_suffix=None):
    """
    Returns a matplotlib figure containing the plotted confusion matrix.

    Args:
    cm_main : array, shape = [n, n]
        a confusion matrix

    class_names (array, shape = [n]): String names of the integer classes
    
    cm_secondary : array, shape = [n, n] (default None)
        a confusion matrix

    treshold : value default is max(cm_main)
        cm_main[i][j] < value =label text in white
        cm_main[i][j] > value =label text in black

    """
    
    figure = plt.figure(figsize=figsize)
    ax = plt.imshow(cm_main, interpolation='nearest', cmap=cmap)
    str_title = "Confusion matrix"
    if accuracy_score is not None:
        str_title = str_title + f" acc:{np.round(accuracy_score*100, decimals=3)}%"
    if title_suffix is not None:
        str_title = str_title + " - "+title_suffix
    plt.title(str_title)
    
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # labels
    if show_label:
        # Use white text if squares are dark; otherwise black.
        if treshold is None:
            threshold = cm_main.max() / 2.
        # write labels
        for i, j in itertools.product(range(cm_main.shape[0]), range(cm_main.shape[1])):
            val = cm_main[i, j]
            if val > 0 or (val==0 and show_zero_label):
                color = "white" if cm_main[i, j] > threshold else "black"
                plt.text(j, i, cm_main[i, j], horizontalalignment="center", color=color)
                if cm_secondary is not None:
                    plt.text(j, i+0.32, cm_secondary[i, j], horizontalalignment="center", color=color)

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return figure


def label_csv_horizontal_to_vertical(label_path, label_path_row,index_col=False, delimiter=",", header=None, index=None):
    """
    transform a label path 
    
    Parameters
    ----------
    param1 : file, str, or pathlib.Path
    
    Returns
    -------
    
    See Also
    --------
    savez : Save several arrays into a ``.npz`` archive
    savetxt, load
    
    Notes
    -----
    
    Examples
    --------
    >>>
    """
    label = pd.read_csv(label_path, index_col=index_col, delimiter=delimiter, header=header)
    if label.shape[0] == 1:
        label = label.transpose()
    label.to_csv(label_path_row, index=index)

############## CALLER CALLE with default args and **kwargs ###############
def caller(name, val=1, **kwargs):
    print("caller args:",name, val, kwargs)
    # valMax is hidden set
    callee(name, val=val, valMax=kwargs.pop('valMax',250), **kwargs)

def callee(name, val=1, valMax = 500, treshold=12):
    print("callee args:",name, val, valMax, treshold)

# caller("vincs", val=8) 
# # caller args: vincs 8 {}
# # callee args: vincs 8 250 12

# caller("vincs", val=8, treshold=50) 
# # caller args: vincs 8 {'treshold': 50}
# # callee args: vincs 8 250 50

# caller("vincs", val=8, valMax=90, treshold=50) 
# # caller args: vincs 8 {'valMax': 90, 'treshold': 50}
# # callee args: vincs 8 90 50

# caller("vincs", val=8, treshold=50, unknownArgs=8) 
# # caller args: vincs 8 {'treshold': 50, 'unknownArgs': 8}
# # ERROR: callee() got an unexpected keyword argument 'unknownArgs'

####################################################################################