import pathlib
import tensorflow as tf
import numpy as np

def get_dataset_mnist():
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0 # data normalization

    return x_train, y_train, x_test, y_test

# adding function for debug and example
def print_dataset_dist(x_train, y_train, x_test, y_test):

    print("Train set data", x_train.shape, "label:", y_train.shape)
    print("Validation set data", x_test.shape, "label", y_test.shape)

    # One-Hot Encoding
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes = 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes = 10)

    print("\nTrain set distribution per class")
    
    for i in np.arange(10):
        mask = y_train == i
        print(i, x_train[mask].shape, 
              y_train[mask].shape,
              y_train_cat[mask].shape)

    print("\nValidation set distribution per class")
    
    for i in np.arange(10):
        mask = y_test == i
        print(i, x_test[mask].shape, 
            y_test[mask].shape, 
            y_test_cat[mask].shape)


    # print("\nValidation dataset distrubition")
    # for i in np.arange(10):
    #     print(f"Class {i}: {np.sum(y_test == i)} samples")

