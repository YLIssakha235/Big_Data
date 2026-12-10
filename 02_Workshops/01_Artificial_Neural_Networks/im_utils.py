

from matplotlib import pyplot as plt
import math
import numpy as np

def showResultsInGrid(x, y_pred, y_gt, nb_to_display, y_confidence_score=None , nb_cols = 3, nb_rows = -1, show_label = False, show_confidence = False, coeff_row_with_label=1.4, coeff_col_with_conf=1.2):
    """
    show the results in a grid of grayscale images
    x data 
        in format (B, row, columns)
        B is the number of size of batch, must be consistent between x and y
    y_gt and y_pred data labels 
        (B, )
    nb_to_display: int
        nb of sample to display
    nb_cols: int
        nb of columns in the grid
    nb_rows: int 
        nb of rows in the grid. Leave -1 to deduce the value with the nb_to_display and nb_cols
    show_label: Boolean
    """
    # if nb_rows <0:
    #     nb_rows = math.floor(nb_to_display/nb_cols)+1

    if nb_rows < 0 : 
        nb_rows = math.ceil(nb_to_display / nb_cols)

    coeff_row = 1
    coeff_col = 1
    if show_label:
        coeff_row = coeff_row_with_label
        if y_confidence_score is not None:
            coeff_col = coeff_col_with_conf
    plt.figure(figsize=(nb_cols*coeff_col, nb_rows*coeff_row))
    for i in np.arange(nb_to_display):
        ax = plt.subplot(nb_rows,nb_cols, i+1)
        
        # ind = idx+i
        ax.set_axis_off()
        if show_label:
            lab = f"{y_gt[i]}, l:{y_pred[i]}"
            if y_confidence_score is not None:
                lab+=f", {y_confidence_score[i]:.2f}"
            plt.title(lab)
        plt.imshow(x[i], cmap="gray")


def imshowAndLabel(x_im, GT_label, pred_label="", figsize=(3, 3)):

    plt.figure(figsize=figsize)

    fig = plt.imshow(x_im, cmap="gray")
    fig.axes.set_axis_off()

    tit = f"label GT:{GT_label}"

    if pred_label != "":
        tit += f" label PRED:{pred_label}"

    plt.title(tit)


def show_image_at(x, y, ind=-1):

    if ind == -1:
        rng = np.random.default_rng()
        ind = rng.integers(0, x.shape[0])

    imshowAndLabel(x[ind], y[ind])