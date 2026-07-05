
# this script is intended to explain the lines of code associated with prediction when dealing with
# logisitc regression models using the scikit-learn module

# this trains the model named "model" on the selected test data
model.fit(X_train, y_train)

# this predicts the class of each data point contained within the test data. The output is a column of 1s
# and 0s: [1 1 1 0 1 0 0 1]
predicted_result = model.predict(X_test)

# two parts to this. "predicted_probabilities = model.predict_proba(X_test)"

# which produces the probabilities associated with each class for each datapoint: [class_0_prob, class_1_prob]
# since there are two classes, it returns two columns.

# "[:, 1]" which selects the probabilities associated with class label 1 (column 2)
# in this case, this refers to the "Arsenal win" class (1). The output of this line is just a column of
# probabilities

predicted_Arsenal_win_probabilities = model.predict_proba(X_test)[:, 1]

# if you wanted to alter the threshold that which classification occurs you could do so manually via:

threshold = 0.60

predicted_result = (
    predicted_Arsenal_win_probabilities >= threshold
).astype(int) #