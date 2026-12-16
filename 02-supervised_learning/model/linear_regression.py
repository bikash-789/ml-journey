import numpy as np

def hypothesis_function(X,W,b):
  """
    parameters:
      X : Feature matrix of shape (n_samples, n_features)
      W : Weight matrix of shape (n_features, n_outputs)
      b : Scalar or bias vector of shape (n_outputs,)

      returns H : Prediction matrix of shape (n_samples, n_outputs)
  """
  if X.ndim != 2 or W.ndim != 2:
        raise ValueError("X and W must be multidimensional")
  if X.shape[1] != W.shape[0]:
    raise ValueError("Invalid shape of X and W")
  H = X @ W + b
  return H

def mean_squared_error(y_actual, y_predicted):
    if y_actual.ndim not in (1, 2) or y_predicted.ndim not in (1, 2):
        raise ValueError("Input must be 1D arrays or 2D column vectors")

    if y_actual.shape != y_predicted.shape:
        raise ValueError("Actual and predicted values must have matching shapes")

    if y_actual.size == 0:
        raise ValueError("Input cannot be empty")

    if y_actual.ndim == 2 and y_actual.shape[1] != 1:
        raise ValueError("2D inputs must be column vectors")

    error = np.square(y_actual-y_predicted)
    error = np.sum(error) / y_actual.size
    return error


import numpy as np

def compute_gradients(X, Y, Y_predicted):
    """
    parameters:
        X: feature matrix of shape (n_samples, n_features)
        Y: actual values of shape (n_samples, 1)
        Y_predicted: predicted values of shape (n_samples, 1)

    return:
        dW: weight gradients of shape (n_features, 1)
        db: bias gradient (scalar)
    """

    # validation - dimensions
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if Y.ndim != 2 or Y_predicted.ndim != 2:
        raise ValueError("Y and Y_predicted must be 2D column vectors.")

    if Y.shape[1] != 1 or Y_predicted.shape[1] != 1:
        raise ValueError("Y and Y_predicted must have one column.")

    if Y.shape != Y_predicted.shape:
        raise ValueError("Y and Y_predicted must have matching shapes.")

    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of samples.")

    if X.shape[0] == 0:
        raise ValueError("Input cannot be empty.")

    m = X.shape[0]
    error = Y_predicted - Y
    dW = (2 / m) * (X.T @ error)
    db = (2 / m) * np.sum(error)

    return dW, db

def gradient_descent_update(W, b, dW, db, learning_rate):
    """
    parameter:
        W: Weight matrix
        b: Bias (scalar)
        dW: Gradient of weights
        db: Gradient of bias
        learning_rate: Learning rate (alpha)
    returns:
        W_updated: updated weight matrix
        b_updated: update bias
    """
    W_updated = W - learning_rate * dW
    b_updated = b - learning_rate * db

    return W_updated, b_updated