def updating(network_size, weights, biases, f_batch_activation, b_batch_preactivation, learning_rate):
  '''
  calculates and returns updated_weights and updated_biases
  '''
  # updating weights and biases
  updated_weights = []
  updated_biases = []

  for i in range(len(network_size)):
    # weight_gradient is not divided by batch to keep the bias and weight relation consistent throughout the network
    weight_gradient = (b_batch_preactivation[i] @ f_batch_activation[i].T)
    updated_weights.append(
        weights[i] - learning_rate * weight_gradient
        )
    # print("weight_gradient: ",weight_gradient)

    bias_gradient = b_batch_preactivation[i].sum(axis=1, keepdims=True)
    updated_biases.append(
        # mean of bias to account for the loss not being averaged out throughout the neurons, its only being averaged per batch. loss = 1/batch_size * (etc)
        # sum of bias coz, we already averaged the loss per batch per neuron, loss = network_size[-1]/batch_size * (etc)
        biases[i] - learning_rate * bias_gradient
        )
    # print("bias_gradient: ",bias_gradient)
  return updated_weights, updated_biases

