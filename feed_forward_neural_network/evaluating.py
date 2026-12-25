import matplotlib.pyplot as plt
import numpy as np

class Eval:

  def __init__(self,):
    pass

  def training_epoch_loss(self, epoch_train_loss):
    x = [i for i in range(len(epoch_train_loss))]
    y = epoch_train_loss

    fig, ax = plt.subplots()
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training Epoch Loss")
    plt.grid(alpha=0.3)
    ax.plot(x, y)
    plt.show()
  
  def validation_epoch_loss(self, epoch_val_loss):
    x = [i for i in range(len(epoch_val_loss))]
    y = epoch_val_loss

    fig, ax = plt.subplots()
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Validation Epoch Loss")
    plt.grid(alpha=0.3)
    ax.plot(x, y)
    plt.show()

  def moving_average_validation_epoch_loss(self, epoch_val_loss, window=10):
    window = 10

    val_moving_avg = np.convolve(
        epoch_val_loss,
        np.ones(window) / window,
        mode="valid"
    )
    x = [i for i in range(len(val_moving_avg))]
    y = val_moving_avg

    fig, ax = plt.subplots()
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Moving Average Validation Epoch Loss")
    plt.grid(alpha=0.3)
    ax.plot(x, y)
    plt.show()

  def moving_average_training_vs_validation_loss(self, epoch_train_loss, epoch_val_loss, window=10):
    val_moving_avg = np.convolve(
        epoch_val_loss,
        np.ones(window) / window,
        mode="valid"
    )

    train = np.asarray(epoch_train_loss)
    val = np.asarray(val_moving_avg)

    # Smooth training loss for easier comparison
    train_smooth = np.convolve(
        train, np.ones(window) / window, mode="valid"
    )

    plt.figure(figsize=(12, 6))

    plt.plot(train, alpha=0.2, label="Training loss (raw)")
    plt.plot(
        np.arange(window - 1, len(train)),
        train_smooth,
        label="Training loss (10-epoch average)"
    )

    plt.plot(
        val,
        label="Validation loss (10-epoch average)"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
