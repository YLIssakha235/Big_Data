# Ce code permet de faire un entrainement en pur python et c'est bien plus réutilisable
#  que Jupyter notebook

import pathlib
import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
import datetime
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import tensorflow.keras.metrics
import Models as mod
### Vincent
import tensorflow_utils as tfu
import Datasets
import trainer
import im_utils as imu

def main():
    
    # load and normalize dataset
    x_train, y_train, x_test, y_test = Datasets.get_dataset_mnist()


    # display dataset statistics
    Datasets.print_dataset_dist(x_train, y_train, x_test, y_test)

    # display a random image
    #imu.show_image_at(x_train, y_train)

    # save the image
    #plt.savefig("./results/figureSample.png")

    # define the models 
    models = [
        {
            "model": mod.create_simple_ann(
                10,
                input_shape=(28, 28),
                show_summary=True
            ),
            "name": "model_simple_ann"
        }
    ]

    # train each model
    # for item in models:
    #     trainer.train_classification_basic(
    #         item["model"],
    #         x_train, y_train,
    #         item["name"],
    #         epochs=30,
    #         validation_split=0.25,
    #         result_path="./results/{model_name}/"

    #     )

    for item in models:

        trainer.train_classification(
            item["model"],
            x_train,
            y_train,
            item["name"],
            epochs=10,
            validation_split=0.25,
            checkpoint_history_path_template="weights/{model_name}/weights-epoch-{epoch:02d}-{val_loss:.2f}.weights.h5",
            checkpoint_best_path_template="weights/{model_name}/weights-best.weights.h5",
            log_dir_template="logs/fit/" + datetime.datetime.now().strftime("%Y.%m.%d-%H.%M.%S") + "_{model_name}",
            early_stopping_patience=8
        )

def evaluate_one_model_only(model_name):

    # load the dataset
    x_train, y_train, x_test, y_test = Datasets.get_dataset_mnist()

    print(f"nb y_test = {y_test.shape}")

    # load the trained mpodel 
    model = mod.create_simple_ann(
        10,
        input_shape=(28, 28),
        show_summary=True,
        init_weights_path=f"./weights/{model_name}/manual_save.weights.h5"
    )

    # evaluate the model 
    model.evaluate(x_test, y_test, verbose=2)

    
    # Generate the confusion matrix
    tfu.model_to_confusion_matrix(
        model,
        x_test,
        y_test
    )

    # Save the confusion matrix
    plt.savefig(
        f"results/{model_name}/confusion_matrix_testset.png"
    )

    plt.close()

    # display and save wrong predictions
    trainer.show_wrong_results_in_grid(
        model,
        x_test,
        y_test,
        nb_to_display = 16 * 10,
        nb_cols = 16, 
        start_idx = 0
    )

    plt.savefig(f"results/{model_name}/wrong_label_testset.png")
    plt.close()

if __name__ == '__main__':
    # main program
    main()

    # Evaluation 
    #evaluate_one_model_only("model_simple_ann")


