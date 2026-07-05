
# This script explains the Pipeline class and its associated attributes and functions in the scikit-learn
# module.


# Fundamentally, Pipelining is a way for you to combine the data preprocessing and the model training into
# a single step coding-wise. This makes the code easier to implement overall easier to read.

# This particular script takes the example of logistic regression. Below is an example of how this is
# implemented in code

# The Pipeline class has the general form: Pipeline(steps = [ (step 1), (step 2) ... (step n) ] )
# In this case step 1 scales the input data, whilst step 2 passes the data into a logistic regression model
# with the associated random_state, max. iteration number, etc

# Note: the order of the steps matters here

model = Pipeline(steps=[

    # this scales each input features using the following formula:
    # (original feature value  - mean value of feature in training data) / stndrd deviation of
                                                                        # feature in training data
# note that the standard deviations and means are only calculated on the training data. The X_test data
    # also still uses these values for its own scaling
    ("scaler", StandardScaler()), # you refer to this step using model.named_steps["scaler"]


# this is the logistic regression step you refer to this step using model.named_steps["logistic_regression"]
    ("logistic_regression", LogisticRegression(
        random_state=42,# this controls the randomness used by solvers in some parts of the fitting
        # process. Thouugh it has a limited effect when using the lbfgs solver

        max_iter=1000 # max no. iterations to learn the optimal coefficient values
    ))
])


# note that several other parameters exist in the logistic_regression function

LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    tol=0.0001,
    fit_intercept=True,
    class_weight=None,
    random_state=42
)
'''
| Parameter           | Example                   | What it controls                                                                            |
| ------------------- | ------------------------- | ------------------------------------------------------------------------------------------- |
| `penalty`           | `penalty="l2"`            | The type of regularisation penalty used.                                                    |
| `C`                 | `C=1.0`                   | The inverse strength of regularisation. Smaller values mean stronger regularisation.        |
| `solver`            | `solver="lbfgs"`          | The optimisation algorithm used to find coefficient values.                                 |
| `max_iter`          | `max_iter=1000`           | Maximum number of optimisation iterations allowed.                                          |
| `tol`               | `tol=0.0001`              | How small the coefficient changes must become before the solver considers itself converged. |
| `fit_intercept`     | `fit_intercept=True`      | Whether to learn an intercept, (b_0), in the logistic-regression equation.                  |
| `class_weight`      | `class_weight="balanced"` | Lets you give more importance to under-represented classes.                                 |
| `random_state`      | `random_state=42`         | Controls randomness for relevant solvers, helping reproducibility.                          |
| `dual`              | `dual=False`              | Uses an alternative mathematical formulation; mainly relevant with `solver="liblinear"`.    |
| `l1_ratio`          | `l1_ratio=0.5`            | Controls the L1/L2 mix when using elastic-net regularisation.                               |
| `intercept_scaling` | `intercept_scaling=1`     | Mainly relevant only with `solver="liblinear"` and an intercept enabled.                    |
'''


'''
| Solver            | Broad idea                                                 | Useful when                                                                |
| ----------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------- |
| `lbfgs`           | Approximation to a second-order optimisation method        | A strong general default; suitable for your current small Arsenal dataset  |
| `newton-cg`       | Newton-style method using curvature information            | Dense data; often useful for multiclass problems                           |
| `newton-cholesky` | Newton-style method that explicitly uses a Hessian matrix  | Situations with relatively few features, but it can use substantial memory |
| `liblinear`       | Coordinate-descent-style solver from the LIBLINEAR library | Small datasets; supports L1 regularisation                                 |
| `sag`             | Stochastic Average Gradient method                         | Large datasets; works best when features are scaled                        |
| `saga`            | Improved version of SAG                                    | Large datasets; supports L1, L2, and elastic-net regularisation            |

'''