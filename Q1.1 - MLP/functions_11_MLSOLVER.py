"""
functions_11_MLSOLVER.py  --  Question 1.1: full minimization of a shallow MLP

Functions marked GIVEN are already written: do not modify them.
All the other functions were written by the group. 

Do NOT change the names, the arguments and the output shapes.

CONVENTIONS (the same in all the questions) 
  * X is a matrix (P, n), one row per pattern;  Y is an array (P,);  data_set = (X, Y).
  * omega is ONE 1-D array (scipy.optimize.minimize works on a single vector of variables):
        omega = [ v | W | b ]      v : (N,)    output weights
                                   W : (N, n)  input weights, row j = neuron j (flattened row by row inside omega)
                                   b : (N,)    biases
    so omega has N + N*n + N components.  unpack_omega_mlp / pack_omega_mlp convert back and forth.
  * N, sigma, rho are ALWAYS input arguments (no global variables).
  * E(omega, data_set, N, sigma, rho) is the REGULARIZED error (rho > 0).
"""


import numpy as np
import pandas as pd
from itertools import product
from scipy.optimize import minimize
from sklearn.model_selection import KFold
import time
import matplotlib
matplotlib.use("Agg")                            # the plot is only SAVED, never shown on screen
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------------------------
# DATA 
# ----------------------------------------------------------------------------------------------
def data_extraction(file):
    """GIVEN. Reads Dataset.csv (first row = header x1,x2,y, then the 250 rows of data).
    Output: X (P, n) with the inputs (all columns but the last), Y (P,) with the targets (last column)."""
    data_frame = pd.read_csv(file, header=0)
    X = data_frame.iloc[:, :-1].values
    Y = data_frame.iloc[:, -1].values
    return X, Y

def unpack_omega_mlp(omega, N, n=2): 
    """Splits omega = [v | W | b] into v (N,), W (N, n), b (N,)."""
    v = omega[0:N]
    W = np.reshape(omega[N:N + N * n], (N, n))
    b = omega[N + N * n:N + N * n + N]
    return v, W, b


def pack_omega_mlp(v, W, b):
    """Inverse of unpack_omega_mlp: builds the single vector omega = [v | W | b]."""
    return np.concatenate((v, W.flatten(), b))


# ----------------------------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------------------------
def g(t, sigma):
    """Activation function g(t; sigma) = tanh(sigma * t). 
    Input t: array of any shape.  Output: array with the same shape as t."""
    return np.tanh(sigma * t)


def dg(t, sigma):
    """Derivative of g with respect to t.
    Input t: array of any shape.  Output: array with the same shape as t."""
    derivate = sigma * (1 - np.tanh(sigma * t) ** 2)
    return derivate


def MLP(omega, X, N, sigma):
    """Output of the shallow MLP with linear output unit, for ALL the patterns at once (no loop over the patterns):
    Inputs : omega (N + N*n + N,),  X (P, n),  N,  sigma
    Output : f (P,)   one value per pattern
    """
    n = X.shape[1]
    v, W, b = unpack_omega_mlp(omega, N, n)
    t = np.dot(X, W.T) + b  # (P, N)
    f = np.dot(g(t, sigma), v)  # (P,)
    return f


def E(omega, data_set, N, sigma, rho):
    """Regularized training error
    Inputs : omega, data_set = (X, Y),  N,  sigma,  rho
    Output : a scalar (float)
    """
    X, Y = data_set
    P = len(Y)
    f = MLP(omega, X, N, sigma)  # (P,)
    MSE = np.sum((f - Y) ** 2) / (2 * P)
    penalty = (rho / 2)* np.sum(omega ** 2)
    error = MSE + penalty
    return error


def grad_E(omega, data_set, N, sigma, rho):
    """EXACT gradient of E with respect to ALL the variables omega = (v, W, b)
    Inputs : omega, data_set = (X, Y),  N,  sigma,  rho
    Output : array with the same shape as omega, in the same order: [ dE/dv | dE/dW (row by row) | dE/db ]
    DOUBLE CHECK (Not Mandatory) : scipy.optimize.check_grad(E, grad_E, omega0, data_set, N, sigma, rho) compares grad_E with finite differences.
    """
    X, Y = data_set
    n = X.shape[1]
    P = len(Y)
    v, W, b = unpack_omega_mlp(omega, N, n)
    t = np.dot(X, W.T) + b  # (P, N)
    G = g(t, sigma)  # (P, N)
    f = np.dot(G, v)  # (P,)
    e = f - Y  # (P,)
    dE_dv = np.dot(G.T, e) / P + rho * v  # (N,)
    dG = dg(t, sigma)  # (P, N)
    delta = (np.reshape(e, (P, 1)) * v) * dG / P # (P, N): e (P,1) times v (N,) broadcast as a row
    dE_db = np.sum(delta, axis=0) + rho * b  # (N,)
    dE_dW = np.dot(delta.T, X) + rho * W  # (N, n)
    gradiente = pack_omega_mlp(dE_dv, dE_dW, dE_db)
    return gradiente


# ----------------------------------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------------------------------
def train_MLP(data_set, N, sigma, rho, seed, tol=1e-6, maxiter=10000, maxfun=12000):
    """Training code of the MLP: minimizes E with a routine of scipy.optimize and the exact gradient.
    N, sigma and rho MUST be input arguments (mandatory).

    Inputs : data_set = (X, Y) = training data;  N, sigma, rho;  seed of the random starting point;
             tol, maxiter = parameters of the solver
    Output : res    (the OptimizeResult returned by scipy.optimize.minimize),
             omega0 (the starting point),
             t_opt  (seconds spent in the solver only: from when the solver is called until it stops)
    """
    X, Y = data_set
    n = X.shape[1]
    d = N + N * n + N  # total number of parameters
    np.random.seed(seed)
    omega0 = np.random.randn(d)  # random starting point (standard normal)
    # Stopping criterion = stationarity: ||grad E(omega_k)||_inf <= tol (gtol of L-BFGS-B: the LARGEST component
    # of the gradient). The run file prints the Euclidean norm ||grad E||_2, which can be a bit larger than tol.
    # ftol is set very small so that the solver does NOT stop earlier only because E decreases slowly
    # with tol = 2e-5 (run file) the solver stops by stationarity before maxiter = 10000.
    t0 = time.time()
    res = minimize(E, omega0, args=(data_set, N, sigma, rho), jac=grad_E, method='L-BFGS-B',
                   options={'gtol': tol, 'ftol': 1e-12, 'maxiter': maxiter, 'maxfun': maxfun})
    t_opt = time.time() - t0
    return res, omega0, t_opt


# ----------------------------------------------------------------------------------------------
# HYPER-PARAMETERS SELECTION: K-FOLD CROSS-VALIDATION
# ----------------------------------------------------------------------------------------------
# NB: only grid_search is COMMENTED OUT in the submitted code (it must not be executed, as required).
# kfold_cv is defined (defining it does not execute anything). To run the hyper-parameter search remove
# the leading "# " from grid_search below and uncomment the grid search lines in the run file.

def kfold_cv(X_train, Y_train, N, sigma, rho, seed, K=5, split_seed=0):
    """K-fold cross-validation of ONE choice of hyper-parameters (N, sigma, rho).
    Inputs : X_train (P, n), Y_train (P,), N, sigma, rho, seed (starting point), K, split_seed
    Output : the validation error averaged over the K folds (a float)
    """
    kf = KFold(n_splits=K, shuffle=True, random_state=split_seed)
    val_errors = []
    for train_idx, val_idx in kf.split(X_train):
        X_tr, Y_tr = X_train[train_idx], Y_train[train_idx]
        X_val, Y_val = X_train[val_idx], Y_train[val_idx]
        data_set_tr = (X_tr, Y_tr)
        data_set_val = (X_val, Y_val)
        res, omega0, t_opt = train_MLP(data_set_tr, N, sigma, rho, seed, tol=1e-5)  # tol of the grid search
        val_error = E(res.x, data_set_val, N, sigma, 0.0)  # validation error WITHOUT the penalty
        val_errors.append(val_error)
    mean_val_error = np.sum(val_errors) / K
    return mean_val_error


# ----------------------------------------------------------------------------------------------
# HYPER-PARAMETERS SELECTION: GRID SEARCH
# ----------------------------------------------------------------------------------------------
# def grid_search(X_train, Y_train, grid, K=5, split_seed=0):
#     """Grid search of the hyper-parameters with kfold_cv (training set ONLY).
#
#     Inputs : X_train (P, n), Y_train (P,)
#              grid = dictionary of lists, e.g. {"N": [...], "sigma": [...], "rho": [...], "seed": [...]}
#                     (rho must be in [1e-5, 1e-3]; the seeds of the starting point can be part of the grid)
#              K, split_seed : as in kfold_cv
#     Output : (best, best_err):  best = dictionary with the best values {"N":..., "sigma":..., "rho":..., "seed":...},
#              best_err = the corresponding mean validation error
#     """
#     best_err = float('inf')
#     best = None
#     for N, sigma, rho, seed in product(grid["N"], grid["sigma"], grid["rho"], grid["seed"]):
#         val_error = kfold_cv(X_train, Y_train, N, sigma, rho, seed, K, split_seed)
#         if val_error < best_err:
#             best_err = val_error
#             best = {"N": N, "sigma": sigma, "rho": rho, "seed": seed}
#     return best, best_err


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_of_the_function(f, title, path):
    """GIVEN. Saves (does not show) the 3D plot of the approximating function on [-2,2]x[-3,3].
    f : function that takes an array Xg (M, 2) and returns the predictions (M,)   
    path : name of the png file, e.g. 'img_11_GroupName.png'"""
    x1 = np.linspace(-2, 2, 100)
    x2 = np.linspace(-3, 3, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Xg = np.column_stack((X1.ravel(), X2.ravel()))
    Z = np.reshape(f(Xg), X1.shape)
    fig = plt.figure()
    ax = plt.axes(projection="3d")
    ax.plot_surface(X1, X2, Z, rstride=1, cstride=1, cmap="viridis")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)

