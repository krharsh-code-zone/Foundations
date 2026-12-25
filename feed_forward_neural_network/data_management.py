import numpy as np
import pandas as pd

def suffle(x, y):
    '''
    training and testing data formate: (examples, features)
    x_training, x_testing: (exaples, features)
    y_training, y_testing: (examples, targets)

    Takies input as x,y : (x_training, y_training) or  (x_testing, y_testing)
    returns a suffled array along examples.
    '''
    idx = np.random.permutation(x.shape[0])
    x_suffled = x[idx]
    y_suffled = y[idx]

    return x_suffled, y_suffled

def target_extraction(data, n_last_features):
    y_data = data.T[-n_last_features: len(data[0])].T
    x_data = data.T[:-n_last_features].T

    # y_test = test_data.T[-n_last_features: len(test_data[0])].T
    # x_test = test_data.T[:-n_last_features].T

    return x_data, y_data

def normalization(x = "train/test data"):
    for i in x.columns:
        temp_mean = x[i].mean()
        temp_std = x[i].std()
        x[i] = (x[i] - temp_mean)/temp_std

    temp = x.to_numpy()
    return temp


def data_splitting(train_data_path, test_data_path, no_of_target_per_example):
    train_df = pd.read_csv(train_data_path)
    test_df = pd.read_csv(test_data_path)
    # print(type(train_df), test_df)

    # train_df.info()
    # test_df.info()
    train_df = train_df.round(2)
    test_df = test_df.round(2)

    train_data = normalization(train_df)
    test_data = normalization(test_df)

    x_train, y_train = target_extraction(train_data, n_last_features= no_of_target_per_example)
    x_test, y_test = target_extraction(test_data, n_last_features= no_of_target_per_example)

    return x_train, y_train, x_test, y_test

# if __name__ == "__main__":
#     data_splitting(
#         train_data_path= "D:/college/sem7/nn/demo_data/california_housing_train.csv",
#         test_data_path= "D:/college/sem7/nn/demo_data/california_housing_test.csv",
#     )
