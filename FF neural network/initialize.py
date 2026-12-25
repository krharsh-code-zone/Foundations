import pandas as pd
import numpy as np

def he(prev_neurons, next_neurons):
  std = np.sqrt(2/prev_neurons) # standard deviation for HE initialization
  return np.random.randn(next_neurons, prev_neurons) * std

def xavier(prev_neurons, next_neurons, method="uniform"):
  if method == "uniform":
    limit = np.sqrt(6 / (prev_neurons + next_neurons))
    return np.random.uniform(-limit, limit, (next_neurons, prev_neurons))
  elif method == "normal":
    std = np.sqrt(2 / (prev_neurons + next_neurons))
    return np.random.randn(next_neurons, prev_neurons) * std

  else:
    raise ValueError("unknoen xavier method")

def ini(input_length, network_size, method="he"):
  '''
  this funtion generates randow weights and biases, based on Kaiming HE initialization
  input_lenght --> int
  network_size --> list of number of neurons in each layer, eg: [5,4,2]. output layer has 2 neurons
  '''
  weights = []
  biases = []
  # print(input_length)
  prev_neurons = input_length
  for neurons in network_size:

    if method == "he":
      w = he(prev_neurons, neurons)
    elif method == "xavier":
      w = xavier(prev_neurons, neurons)

    else:
      raise ValueError("Unknown initialization method")

    b = np.zeros((neurons,1))

    biases.append(b)
    weights.append(w)

    prev_neurons = neurons

  return weights,biases