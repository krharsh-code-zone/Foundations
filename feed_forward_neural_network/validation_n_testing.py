from forward_pass import forwardpass
from loss_calculation import Loss

class Val_Testing:

  def __init__(self, weights, biases, fixed_batch_size, x_test_suffled, y_test_suffled, activation_list):
    self.weights = weights
    self.biases = biases
    self.fixed_batch_size = fixed_batch_size
    self.x_test_suffled = x_test_suffled
    self.y_test_suffled = y_test_suffled
    self.activation_list = activation_list


  def validation(self):
    '''
    return one validation loss per epoch
    '''
    batch_size = self.fixed_batch_size
    val_loss = []

    for v in range(0, len(self.x_test_suffled), batch_size):

      x = self.x_test_suffled[v : v + batch_size].T
      y = self.y_test_suffled[v : v + batch_size].T
      batch_size = len(y)

      # forward pass
      f_batch_z, f_batch_a = forwardpass(x, self.weights, self.biases, self.activation_list)
      # loss
      loss_class = Loss(f_batch_a[-1], y, batch_size,)
      loss = loss_class.forward(loss_type="mse")
      # loss history
      val_loss.append(loss.mean())
    
    # validation loss
    val_loss_length = len(val_loss)
    epoch_val_loss = 0
    for vl in val_loss:
      epoch_val_loss += vl / val_loss_length
    
    return epoch_val_loss

    
  def testing(self, epochs):

    avg_epoch_val_loss_temp = []

    for epoch in range(epochs):
    
      epoch_val_loss = self.validation()
      avg_epoch_val_loss_temp.append(epoch_val_loss)

    return avg_epoch_val_loss_temp
