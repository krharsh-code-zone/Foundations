from activation_functions import Activation
from loss_calculation import Loss

class Backpropagation:
  def __init__(self, network_size, weights, biases, f_batch_preactivation, f_batch_activation, batch_size, target, activation_list):
    self.network_size = network_size
    self.weights = weights
    self.biases = biases
    self.f_batch_z = f_batch_preactivation
    self.f_batch_a = f_batch_activation
    self.batch_size = batch_size
    self.target = target
    self.activation_list = activation_list

    self.y_pred = self.f_batch_a[-1]

    self.loss = Loss(f_batch_activation[-1], target, batch_size, )
    self.activation = Activation()

  def last_layer(self, b_batch_z):
    b_last_layer_z = (
        self.loss.derivative(loss_type = "mse") *
        self.activation.derivative(self.f_batch_z[-1], activation_func= self.activation_list[-1]))
    b_batch_z[-1] = b_last_layer_z
    b_last_layer_z
    return b_last_layer_z

  # backward pass
  def backwardpass(self,):
    '''
    calculates and return:
    z: b_batch_preactivation ()
    '''
    b_batch_z = [None]*len(self.f_batch_z)
    delta = self.last_layer(b_batch_z)


    for m in range(len(self.network_size)-2,-1,-1):

      # print(m)
      delta = (
          (self.weights[m+1].T)@(delta)) * (self.activation.derivative(self.f_batch_z[m], activation_func= self.activation_list[m])
          )
      b_batch_z[m] = delta
      # print("back: ",m ,activation_list[m])
      # print(b_batch_preactivation)

      # print(delta, m)

    return b_batch_z
