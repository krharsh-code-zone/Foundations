import numpy as np

class Loss:

  def __init__(self, y_pred, target, batch_size, epsilon=1e-15,):
    self.y_pred = y_pred
    self.target = target
    self.batch_size = batch_size
    self.epsilon = epsilon


  def forward(self, loss_type="mse"):
    loss_type = loss_type.lower()

    if loss_type == "bce":
      y_pred = np.clip(self.y_pred, self.epsilon, 1 - self.epsilon) # self.y_pred contains 0 and 1, not good inside log. so using clipped
      return -np.mean( self.target * np.log(y_pred) + (1-self.target) * np.log(1-y_pred))

    elif loss_type == "mse":
      return np.mean((self.y_pred - self.target)**2)

  def derivative(self, loss_type="mse"):
    loss_type = loss_type.lower()

    if loss_type == "bce":
      # combine with classification activation in output layer (sigmoid + BCE)
      # simplified derivative of BCE combined with sigmoid.
      # it is not the derivative of BCE with respect to the predicted probability alone.

      # print("f_batch_activation[-1]: ",f_batch_activation[-1],"target:", target)
      return (self.y_pred - self.target) / self.y_pred.size

    elif loss_type == "mse":
      return 2 * (self.y_pred - self.target) / self.y_pred.size

