

# creates a copy of the test data that can be used as a results table
results = X_test.copy()

# adds a column to the test data copy that shows the actual match result
# (since y_test is the actual match result associated with the test data)
results["actual_result"] = y_test

# this adds a column to the results table that shows the predicted classes
results["predicted_result"] = predicted_result

# this adds a column to the results table that shows the predicted probabilities
# associated with a home win and rounds it to 3dp
results["predicted_Arsenal_win_probability"] = predicted_Arsenal_win_probabilities.round(3)

print("Test-set predictions:")
print(results)
print()

# accuracy score compares row by row if the predictions were correct or not
# and then calculates an overall accuracy score
print("Accuracy:")
print(round(accuracy_score(y_test, predicted_result), 3))
print()

print("Classification report:")
print(classification_report(y_test, predicted_result, zero_division=0))

# classification report contains more useful information about the performance of the
# model

'''
| Measure   | Meaning                                                           |
| --------- | ----------------------------------------------------------------- |
| Precision | When the model predicted a class, how often was it correct?       |
| Recall    | Of all real examples of a class, how many did the model identify? |
| F1-score  | A balance between precision and recall                            |
| Support   | Number of actual test examples in that class                      |
'''