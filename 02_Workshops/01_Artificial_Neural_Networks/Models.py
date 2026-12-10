import os

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import tensorflow as tf
import datetime



def create_simple_ann(num_classes, input_shape = (28, 28), show_summary=True, init_weights_path=None):

    # create the model architecture
    model = tf.keras.models.Sequential([
        keras.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes)
    ])

    # display the model summary
    if show_summary:
        model.summary()

    # define the loss function 
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True)

    # define the optimizer
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=0.001
    )

    # compile the model
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=['accuracy']
    )

    # load previously saved weights if provided
    if init_weights_path is not None:
        model.load_weights(init_weights_path)

    return model
    