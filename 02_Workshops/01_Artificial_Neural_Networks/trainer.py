import math
import pathlib
import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
import datetime
import tensorflow_utils as tfu
import im_utils as imu 


def plot_history_accuracy(history):

    plt.figure()

    epochs = range(1, len(history.history['accuracy']) + 1)

    plt.plot(epochs, history.history['accuracy'],
             label='Training accuracy', marker='o')

    plt.plot(epochs, history.history['val_accuracy'],
             label='Validation accuracy', marker='o')

    plt.title('Model accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)


def plot_history_loss(history):

    plt.figure()

    epochs = range(1, len(history.history['loss']) + 1)

    plt.plot(epochs, history.history['loss'],
             label='Training loss', marker='o')

    plt.plot(epochs, history.history['val_loss'],
             label='Validation loss', marker='o')

    plt.title('Model loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

def train_classification_basic(
    model, x, y, model_name,
    class_names=None,
    epochs=10,
    validation_split=0.25,
    result_path="./results/{model_name}/"
):

    print(f"Train {model_name}")

    if class_names is None:
        unique_label = np.unique(y)
        class_names = [str(it) for it in unique_label]

    # Update the path with the model name
    result_path = result_path.replace("{model_name}", model_name)

    # Create the results directory
    os.makedirs(result_path, exist_ok=True)

    # Run the training
    history = model.fit(
        x, y,
        epochs=epochs,
        validation_split=validation_split
    )

    # Save accuracy history
    plot_history_accuracy(history)
    plt.savefig(os.path.join(result_path, "history_accuracy.png"))
    plt.close()

    # Save loss history
    plot_history_loss(history)
    plt.savefig(os.path.join(result_path, "history_loss.png"))
    plt.close()

    # Save the model weights
    weights_path = f"./weights/{model_name}/"
    os.makedirs(weights_path, exist_ok=True)

    model.save_weights(
        os.path.join(weights_path, "manual_save.weights.h5")
    )


def show_wrong_results_in_grid(
    model, x, y, nb_to_display,
    nb_cols=16, start_idx=0, show_label=True
):

    # Create a probability model
    probability_model = tf.keras.Sequential([
        model,
        tf.keras.layers.Softmax()
    ])

    # Get predictions
    y_pred_one_hot = probability_model.predict(x)
    y_pred = np.argmax(y_pred_one_hot, axis=1)

    # Get confidence scores
    y_pred_conf = np.max(y_pred_one_hot, axis=1)

    # Filter wrong predictions
    wrong_pred_idx = y != y_pred

    print("Nb wrong prediction", np.sum(wrong_pred_idx))

    x_fil = x[wrong_pred_idx]
    y_fil = y[wrong_pred_idx]
    y_pred_fil = y_pred[wrong_pred_idx]
    y_pred_conf_fil = y_pred_conf[wrong_pred_idx]

    # Select images to display
    end_idx = start_idx + nb_to_display

    x_fil = x_fil[start_idx:end_idx]
    y_fil = y_fil[start_idx:end_idx]
    y_pred_fil = y_pred_fil[start_idx:end_idx]
    y_pred_conf_fil = y_pred_conf_fil[start_idx:end_idx]

    if len(x_fil) == 0:
        print("No wrong predictions to display")
        return

    # Display wrong predictions
    imu.showResultsInGrid(
        x_fil,
        y_pred_fil,
        y_fil,
        nb_to_display=len(x_fil),
        y_confidence_score=y_pred_conf_fil,
        nb_cols=nb_cols,
        show_label=show_label,
        coeff_row_with_label=1.4
    )

def train_classification(
    model, x, y, model_name,
    class_names=None,
    epochs=10,
    validation_split=0.25,
    result_path="./results/{model_name}/",
    checkpoint_history_path_template="weights/{model_name}/weights-epoch-{epoch:02d}-{val_loss:.2f}.weights.h5",
    checkpoint_best_path_template="weights/{model_name}/weights-best.weights.h5",
    log_dir_template="logs/fit/" + datetime.datetime.now().strftime("%Y.%m.%d-%H.%M.%S") + "_{model_name}",
    early_stopping_patience=-1
):

    print(f"Train {model_name}")

    if class_names is None:
        unique_label = np.unique(y)
        class_names = [str(it) for it in unique_label]

    # Update paths with the model name
    result_path = result_path.replace(
        "{model_name}", model_name
    )

    checkpoint_history_path_template = (
        checkpoint_history_path_template.replace(
            "{model_name}", model_name
        )
    )

    checkpoint_best_path_template = (
        checkpoint_best_path_template.replace(
            "{model_name}", model_name
        )
    )

    log_dir = log_dir_template.replace(
        "{model_name}", model_name
    )

    # Create directories
    os.makedirs(result_path, exist_ok=True)

    os.makedirs(
        os.path.dirname(checkpoint_history_path_template),
        exist_ok=True
    )

    os.makedirs(
        os.path.dirname(checkpoint_best_path_template),
        exist_ok=True
    )

    os.makedirs(log_dir, exist_ok=True)

    # Define callbacks list
    cb_list = []

    # Checkpoint history
    # Checkpoint with history of progression
    cp_history_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_history_path_template,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        save_freq="epoch",
        verbose=1
    )

    cb_list.append(cp_history_callback)

    # TODO: Checkpoint best
    # Checkpoint only best save and overwrite
    cp_best_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_best_path_template,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        save_freq="epoch",
        verbose=1
    )

    cb_list.append(cp_best_callback)

    # TODO: TensorBoard

    # TODO: Early stopping

    # Run the training
    model.fit(
        x, y,
        epochs=epochs,
        validation_split=validation_split,
        callbacks=cb_list
    )