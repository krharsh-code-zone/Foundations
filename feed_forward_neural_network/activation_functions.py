import numpy as np

class Activation:
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, z, activation_func):
      activation_func = activation_func.lower()
      
      if activation_func == "relu":
          return np.maximum(0, z)

      elif activation_func == "leaky_relu":
          return np.maximum(self.alpha * z, z)

      elif activation_func == "sigmoid":
          # Numerically stable sigmoid
          return np.exp(-np.logaddexp(0, -z))

      elif activation_func == "tanh":
          return np.tanh(z)

      elif activation_func == "softplus":
          return np.logaddexp(0, z)

      elif activation_func == "elu":
          return np.where(z > 0, z, self.alpha * np.expm1(z))

      elif activation_func == "swish":
          s = np.exp(-np.logaddexp(0, -z))
          return z * s

      elif activation_func == "linear":
          return z

      # elif self.activation == "softmax":
      #     # Normalize across neurons, separately per sample
      #     e = np.exp(z - np.max(z, axis=0, keepdims=True))
      #     return e / np.sum(e, axis=0, keepdims=True)

      else:
          raise ValueError("Unknown activation")

    def derivative(self, z, activation_func):
      activation_func = activation_func.lower()

      if activation_func == "relu":
          return np.where(z > 0, 1.0, 0.0)

      elif activation_func == "leaky_relu":
          return np.where(z > 0, 1.0, self.alpha)

      elif activation_func == "sigmoid":
          a = self.forward(z, activation_func="sigmoid")
          return a * (1 - a)

      elif activation_func == "tanh":
          a = np.tanh(z)
          return 1 - a**2

      elif activation_func == "softplus":
          return np.exp(-np.logaddexp(0, -z))

      elif activation_func == "elu":
          return np.where(z > 0, 1.0, self.alpha * np.exp(z))

      elif activation_func == "swish":
          s = np.exp(-np.logaddexp(0, -z))
          return s + z * s * (1 - s)

      elif activation_func == "linear":
          return np.ones_like(z)

      # elif self.activation == "softmax":
      #     raise NotImplementedError(
      #         "Softmax requires a Jacobian or fused cross-entropy gradient"
      #     )

      else:
          raise ValueError("Unknown activation")