from activation_functions import Activation

activation = Activation(alpha = 0.01)

def forwardpass(x, weights, biases, activation_list):
  '''
  calculates and returns
  z: f_batch_preactivation
  a: f_batch_activation
  x(input) is 2d mat of dimensions (features, batch_size)
  '''
  f_batch_preactivation = []
  f_batch_activation = [x]
  a = x
  for i in range(len(weights)):

    # print("w: ",weights[i], "a: ", a)
    z = (weights[i] @ a)
    # print("z: ",z, "biases[]: ",(biases[i]))
    z += biases[i]

    f_batch_preactivation.append(z)
    if i == len(weights)-1 :
      a = activation.forward(z, activation_func= activation_list[-1])
    else:
      a = activation.forward(z, activation_func= activation_list[i])
    f_batch_activation.append(a)

    # print("forwardpass: ", i, activation_list[i])

  return f_batch_preactivation, f_batch_activation