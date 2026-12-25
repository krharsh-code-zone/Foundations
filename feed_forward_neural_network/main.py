# EDA
from data_management import data_splitting
x_train, y_train, x_test, y_test = data_splitting(
    train_data_path= "D:/college/sem7/nn/demo_data/california_housing_train.csv",
    test_data_path= "D:/college/sem7/nn/demo_data/california_housing_test.csv",
    no_of_target_per_example = 3,
)

# training and validation 
from training_loop import Training

epochs = 650
batch_size = 150
network_size = [6]*4 + [3]
activation_list = ["swish", "leaky_relu", "tanh", "sigmoid", "linear"]
learning_rate = 0.001
window = 10

training = Training(x_train, y_train, x_test, y_test, epochs, batch_size, learning_rate, network_size, activation_list, ini_method="he", loss_type="mse")
epoch_train_loss, epoch_val_loss, weights, biases, best_weights, best_biases = training.training_loop()


# Plotting
from evaluating import Eval

eval = Eval()
eval.training_epoch_loss(epoch_train_loss)
eval.validation_epoch_loss(epoch_val_loss)
eval.moving_average_validation_epoch_loss(epoch_val_loss,10)
eval.moving_average_training_vs_validation_loss(epoch_train_loss, epoch_val_loss, 10)


# Testing
from validation_n_testing import Val_Testing
from data_management import suffle

x_test_suffled, y_test_suffled = suffle(x_test, y_test)
val = Val_Testing(best_weights, best_biases, batch_size, x_test_suffled, y_test_suffled, activation_list)

testing_loss = val.testing(epochs=1)
print(f"testing_loss is {testing_loss}")