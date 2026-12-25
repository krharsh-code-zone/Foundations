import numpy as np
import pandas as pd

from initialize import ini
from data_management import suffle
from forward_pass import forwardpass
from loss_calculation import Loss
from backward_pass import Backpropagation
from updating_w_b import updating
from validation_n_testing import Val_Testing


class Training:
  def __init__(
      self,
      x_train, y_train,
      x_test, y_test,
      epochs,
      batch_size,
      learning_rate,
      network_size,
      activation_list,
      ini_method="he",
      loss_type="mse",
      ):
    self.x_train = x_train
    self.y_train = y_train
    self.x_test = x_test
    self.y_test = y_test
    self.epochs = abs(epochs)
    self.fixed_batch_size = abs(batch_size)
    self.learning_rate = abs(learning_rate)
    self.network_size = network_size
    self.activation_list = activation_list
    self.ini_method = ini_method
    self.loss_type = loss_type

    self.epoch_train_loss = []
    self.epoch_val_loss = []

    if len(self.network_size) != len(self.activation_list):
      raise ValueError("network size does not match with the activation_list")

    # INITIALIZING WEIGHTS
    self.weights, self.biases = ini(len(self.x_train.T), self.network_size, method= self.ini_method)

  def training_loop(self):

    for epoch in range(self.epochs):

        # TRAIN
        x_train_suffled, y_train_suffled = suffle(self.x_train, self.y_train)
        # TEST
        x_test_suffled, y_test_suffled = suffle(self.x_test, self.y_test)

        batch_size = self.fixed_batch_size
        loss_history = []

        for i in range(0, len(self.x_train), batch_size):

            train = x_train_suffled[i : i + batch_size].T
            target = y_train_suffled[i : i+ batch_size].T
            batch_size = len(target)

            # print(f"batch: ({i} : {i + batch_size}), epoch = {epoch}", "batch_szie: ", batch_size)

            # FORWARD PASS
            f_batch_preactivation,f_batch_activation = forwardpass(train, self.weights, self.biases, self.activation_list)

            # LOSS
            loss_class = Loss(f_batch_activation[-1], target, batch_size,)
            loss = loss_class.forward(loss_type=self.loss_type)
            avg_loss = loss.mean() # to convert the vector output from multiple neurons into a single scalar one for gradient descent

            # BACKPROPAGATION
            back_pass = Backpropagation(self.network_size, self.weights, self.biases, f_batch_preactivation, f_batch_activation, batch_size, target, self.activation_list)
            b_batch_preactivation = back_pass.backwardpass()

            # UPDATING
            self.weights, self.biases = updating(self.network_size, self.weights, self.biases, f_batch_activation, b_batch_preactivation, self.learning_rate)

            # INSPECTING PRINTS
            loss_history.append(avg_loss)

        # training loss history
        loss_length = len(loss_history)
        l = 0
        avg_loss_history = 0

        for l in loss_history:
            avg_loss_history += l / loss_length
        self.epoch_train_loss.append(avg_loss_history)

        # validation
        val = Val_Testing(self.weights, self.biases, self.fixed_batch_size, x_test_suffled, y_test_suffled, self.activation_list)
        val_loss = val.validation()
        self.epoch_val_loss.append(val_loss)

        # hunting best weights
        if epoch == 0:
            last_average = self.epoch_val_loss[0]
        
        if val_loss < last_average:
            best_weights =  self.weights.copy()
            best_biases = self.biases.copy()
            last_average = val_loss

        # moving average of validation loss per epoch
        # window_average = np.array(epoch_val_loss[epoch - self.window + 1 : epoch + 1]).mean()
        # if window_average < last_average:
        #   best_weights =  self.weights.copy()
        #   best_biases = self.biases.copy()
        #   last_average = window_average

        # print(f"best weights at epoch {epoch}")
      
    print("Training is Done")
    
    return self.epoch_train_loss, self.epoch_val_loss, self.weights, self.biases, best_weights, best_biases