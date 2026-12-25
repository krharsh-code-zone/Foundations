# Neural Network From Scratch

A feedforward neural network built from scratch using **Python and NumPy**, without relying on deep learning frameworks such as TensorFlow or PyTorch.

The project implements the core components of a neural network, including weight initialization, forward propagation, backpropagation, gradient updates, mini-batch training, and model evaluation.

## Features

- Neural network implemented using NumPy.
- Configurable network architecture and number of neurons per layer.
- Supports multi-feature, multi-output training data.
- Multiple activation functions (Supports different activation per Layer):
  - ReLU
  - elu
  - Swish
  - Leaky ReLU
  - Tanh
  - Sigmoid
  - Linear
  - Softmax (not implemented yet)
- Weight initialization methods:
  - He initialization
  - Xavier initialization
- Loss type:
  - Mean Squared Error (MSE) 
  - Log Loss / Binary Cross-Entropy Loss(BCE)
- Forward propagation and backpropagation.
- Mini-batch gradient descent.
- Training and validation loss tracking.
- Moving-average loss visualization.
- Best-model checkpoint selection using validation loss.
- Evaluation on unseen test data.

## Project Structure

```text
.
├── main.py
├── activation_functions.py
├── backward_pass.py
├── forward_pass.py
├── initialize.py
├── loss_calculation.py
├── update_w_b.py
├── data_management.py
├── training_loop.py
├── evaluating.py
├── validation_n_testing.py
├── demo_data/
│   ├── california_housing_train.csv
│   └── california_housing_test.csv
├── images/
|   ├── Single Output Training
│   |   ├── Learning Rate Comparision.png
|   |   ├── Training Epoch Loss.png
|   |   ├── Validation Epoch Loss.png
|   |   ├── MA VAlidation Epoch Loss.png
│   |   └── MA Training vs MA Validation Loss.png
|   └── Multi-Output Training
|       ├── Training Epoch Loss.png
|       ├── Validation Epoch Loss.png
|       ├── MA VAlidation Epoch Loss.png
│       └── MA Training vs MA Validation Loss.png
└── README.md
```

## Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib

Install dependencies:

```bash
pip install numpy pandas matplotlib
```

## Usage

### 1. Load the dataset

```python
from data_management import data_splitting

x_train, y_train, x_test, y_test = data_splitting(
    train_data_path="demo_data/california_housing_train.csv",
    test_data_path="demo_data/california_housing_test.csv",
)
```

### 2. Train the network

```python
from training_loop import Training

epochs = 650
batch_size = 150
network_size = [6] * 4 + [3]

activation_list = [
    "swish",
    "leaky_relu",
    "tanh",
    "sigmoid",
    "linear",
]

learning_rate = 0.001

training = Training(
    x_train,
    y_train,
    x_test,
    y_test,
    epochs,
    batch_size,
    learning_rate,
    network_size,
    activation_list,
    ini_method="he",
    loss_type="mse",
)

(
    epoch_train_loss,
    epoch_val_loss,
    weights,
    biases,
    best_weights,
    best_biases,
) = training.training_loop()
```

### 3. Visualize training performance

```python
from evaluating import Eval

eval = Eval()

eval.training_epoch_loss(epoch_train_loss)
eval.validation_epoch_loss(epoch_val_loss)
eval.moving_average_validation_epoch_loss(epoch_val_loss, 10)

eval.moving_average_training_vs_validation_loss(
    epoch_train_loss,
    epoch_val_loss,
    10,
)
```

### 4. Evaluate the trained network

```python
from validation_n_testing import Val_Testing
from data_management import suffle

x_test_shuffled, y_test_shuffled = suffle(x_test, y_test)

tester = Val_Testing(
    best_weights,
    best_biases,
    batch_size,
    x_test_shuffled,
    y_test_shuffled,
    activation_list,
)

testing_loss = tester.testing(epochs=1)
print(f"Testing loss: {testing_loss}")
```

## Configuration

You can experiment with the following parameters:

| Parameter | Description |
|---|---|
| `epochs` | Number of training epochs |
| `batch_size` | Number of samples per mini-batch |
| `learning_rate` | Gradient update step size |
| `network_size` | Number of neurons in each layer |
| `activation_list` | Activation function for each layer |
| `ini_method` | Weight initialization method |
| `loss_type` | Loss function used for training |
| `window` | Moving-average window for loss visualization |

## Learning Objective

The main objective of this project is to understand and implement the mathematics behind neural networks rather than relying on existing deep learning libraries.

Future improvements may include additional loss functions, optimizers, regularization techniques, and support for different machine learning tasks.

## Note

The example above passes the test dataset into the `Training` class for validation. For a rigorous evaluation, use three separate datasets:

- **Training set:** Used to update the network's weights and biases.
- **Validation set:** Used to monitor performance and select the best checkpoint.
- **Test set:** Kept untouched during training and model selection, and used only for final evaluation.
