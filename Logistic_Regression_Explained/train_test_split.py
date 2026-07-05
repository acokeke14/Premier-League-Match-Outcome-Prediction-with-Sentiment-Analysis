

# This script is intended to explain how to utilize the train_test_split() function from scikit-learn library

# The main purpose of this function is to split input data into a training set and a testing set - a very
# useful feature when dealing with logistic regression models.

# Consider the below general example:


# This is the inital dataset that is to be split into a training and testing set
X = data[feature_names]
y = data["Home_win"]

# X_train = feature rows used to train the model
# X_test = feature rows that are used as input for the prediction model
# y_train = the actual outcomes corresponding to the rows in X_train
# y_test = the outcome rows that will be compared to the final model predictions on X_test
X_train, X_test, y_train, y_test = train_test_split(
    X, # input data to be split

    y, # these are the actual outcomes that you are trying to predict from the data 'X'
    test_size=0.30, # puts 30% of the data into the testing set. The rest is for training.

    random_state=42, # this determines which '70%' of the data is used as training data

    stratify=y # this looks to keep the proportions in the original data as constant in the test data
                # i.e. if the dataset is 40-60 loss-win, then the test set also tries to remain as such
)
