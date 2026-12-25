"""
functions_12_MLSOLVER.py  --  Question 1.2: full minimization of a shallow (generalized) RBF network

Functions marked GIVEN are already written: do not modify them.
All the other functions were written by the group.

Do NOT change names, arguments and output shapes.

CONVENTIONS (the same in all the questions)
  * X is a matrix (P, n), one row per pattern;  Y is an array (P,);  data_set = (X, Y).
  * omega is ONE 1-D array (scipy.optimize.minimize works on a single vector of variables):
        omega = [ v | c ]      v : (N,)    output weights
                               c : (N, n)  centers, row j = center of unit j (flattened row by row inside omega)
    so omega has N + N*n components.  unpack_omega_rbf / pack_omega_rbf convert back and forth.
  * N, sigma, rho are ALWAYS input arguments (no global variables).
  * E(omega, data_set, N, sigma, rho) is the REGULARIZED error (rho > 0).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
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


def unpack_omega_rbf(omega, N, n=2):
    """Splits omega = [v | c] into v (N,), c (N, n)."""
    v = omega[0:N]
    c = np.reshape(omega[N:N + N * n], (N, n))
    return v, c


def pack_omega_rbf(v, c):
    """Inverse of unpack_omega_rbf: builds the single vector omega = [v | c]."""
    centri_in_fila = c.flatten()
    omega = np.append(v, centri_in_fila)
    return omega


# ----------------------------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------------------------
def phi(r, sigma):
    """Gaussian radial function  phi(r) = exp(-(r / sigma)^2).
    Input r: array of distances of any shape.  Output: array with the same shape as r."""
    campana = np.exp(-(r / sigma) ** 2)
    return campana


def distanze_centri(X, c):
    """Distances between every pattern and every center, for ALL the patterns at once (no loop over the patterns).
    Inputs : X (P, n), c (N, n)
    Output : distanze (P, N),  distanze[p, j] = ||x_p - c_j||
    The loop is over the n = 2 coordinates only: column i of X, reshaped as (P, 1), minus the row c[:, i] of
    shape (N,) gives the (P, N) matrix of the differences on coordinate i (broadcasting)."""
    P, n = X.shape
    N = c.shape[0]
    quadrati = np.zeros((P, N))
    for i in range(n):                                        # loop over the coordinates, NOT over the patterns
        differenze_i = np.reshape(X[:, i], (P, 1)) - c[:, i]  # (P, N): x_pi - c_ji
        quadrati = quadrati + differenze_i ** 2
    distanze = np.sqrt(quadrati)                              # (P, N)
    return distanze


def RBF(omega, X, N, sigma):
    """Output of the RBF network for ALL the patterns at once (no loop over the patterns):
    Inputs : omega (N + N*n,),  X (P, n),  N,  sigma
    Output : f (P,)   one value per pattern
    """
    n = X.shape[1]
    v, c = unpack_omega_rbf(omega, N, n)
    distanze = distanze_centri(X, c)                          # (P, N): ||x_p - c_j||
    Phi = phi(distanze, sigma)                                # (P, N): hidden matrix of the slides
    return np.dot(Phi, v)                                     # f (P,) = Phi v


def E(omega, data_set, N, sigma, rho):
    """Regularized training error
            E(omega) = 1/(2P) * sum_p (f(x_p) - y_p)^2 + rho/2 * ||omega||^2
    Inputs : omega, data_set = (X, Y),  N,  sigma,  rho
    Output : a scalar (float)
    """
    X, Y = data_set
    P = X.shape[0]
    previsioni = RBF(omega, X, N, sigma)
    residui = previsioni - Y
    errore = np.sum(residui ** 2) / (2 * P)
    penalita = rho / 2 * np.sum(omega ** 2)
    return errore + penalita


def grad_E(omega, data_set, N, sigma, rho):
    """EXACT gradient of E with respect to ALL the variables omega = (v, c)
    Inputs : omega, data_set = (X, Y),  N,  sigma,  rho
    Output : array with the same shape as omega, in the same order: [ dE/dv | dE/dc (row by row) ]
        dE/dv_j = 1/P sum_p r_p phi_pj + rho v_j
        dE/dc_j = 2/(P sigma^2) sum_p r_p v_j phi_pj (x_p - c_j) + rho c_j,      r_p = f(x_p) - y_p
    DOUBLE CHECK (Not Mandatory) : scipy.optimize.check_grad(E, grad_E, omega0, data_set, N, sigma, rho) compares grad_E with finite differences.
    """
    X, Y = data_set
    P, n = X.shape
    v, c = unpack_omega_rbf(omega, N, n)
    distanze = distanze_centri(X, c)                          # (P, N)
    Phi = phi(distanze, sigma)                                # (P, N), computed ONCE for f and for the gradient
    residui = np.dot(Phi, v) - Y                              # (P,)
    grad_v = np.dot(Phi.T, residui) / P + rho * v             # (N,)
    pesi = np.reshape(residui, (P, 1)) * v * Phi              # (P, N): r_p * v_j * phi_pj  (v (N,) broadcast as a row)
    coeff = 2 / (P * sigma ** 2)
    # sum_p pesi_pj (x_p - c_j) = (Pesi^T X)_j - (sum_p pesi_pj) c_j
    somme_pesi = np.reshape(np.sum(pesi, axis=0), (N, 1))     # (N, 1)
    grad_c = coeff * (np.dot(pesi.T, X) - somme_pesi * c) + rho * c     # (N, n)
    return pack_omega_rbf(grad_v, grad_c)


# ----------------------------------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------------------------------
def starting_point_rbf(X, N, seed):
    """Random starting point omega0 = [v0 | c0] (seed fixed, for reproducibility):
       v0 normal with mean 0 and standard deviation 0.1;   c0 = N DIFFERENT training patterns chosen at random.
    Inputs : X (P, n) training inputs, N, seed.    Output : omega0 (N + N*n,)"""
    P = X.shape[0]
    rng = np.random.default_rng(seed)
    v0 = rng.normal(0, 0.1, N)
    c0 = X[rng.choice(P, N, replace=False)]                   # (N, n)
    return pack_omega_rbf(v0, c0)


def train_RBF(data_set, N, sigma, rho, seed, tol=1e-6, maxiter=10000):
    """Training code of the RBF network, with respect to BOTH v and c: minimizes E with a routine of
    scipy.optimize and the exact gradient.  N, sigma and rho MUST be input arguments (mandatory).

    Inputs : data_set = (X, Y) = training data;  N, sigma, rho;  seed of the random starting point;
             tol, maxiter = parameters of the solver
    Output : res    (the OptimizeResult returned by scipy.optimize.minimize),
             omega0 (the starting point),
             t_opt  (seconds spent in the solver only: from when the solver is called until it stops)
    """
    X, Y = data_set
    omega0 = starting_point_rbf(X, N, seed)
    # Stopping criterion = stationarity: ||grad E(omega_k)||_inf <= tol (gtol of L-BFGS-B).
    # ftol is set very small so that the solver does NOT stop earlier only because E decreases slowly.
    # maxfun = 2*maxiter: scipy's default limit on function evaluations (15000) could stop the solver before maxiter.
    inizio = time.time()
    res = minimize(E, omega0,
                   args=(data_set, N, sigma, rho),
                   jac=grad_E,
                   method="L-BFGS-B",
                   options={"gtol": tol, "ftol": 1e-12, "maxiter": maxiter, "maxfun": 2 * maxiter})
    t_opt = time.time() - inizio
    return res, omega0, t_opt


# ----------------------------------------------------------------------------------------------
# HYPER-PARAMETERS SELECTION: K-FOLD CROSS-VALIDATION
# ----------------------------------------------------------------------------------------------
# NB: only grid_search is COMMENTED OUT in the submitted code (it must not be executed, as required).
# kfold_cv is defined (defining it does not execute anything). To run the hyper-parameter search remove
# the leading "# " from grid_search below and uncomment the grid search lines in the run file.

def kfold_cv(X_train, Y_train, N, sigma, rho, seed, K=5, split_seed=0):
    """K-fold cross-validation of ONE choice of hyper-parameters (N, sigma, rho).
    Inputs : X_train (P, n), Y_train (P,), N, sigma, rho, seed (starting point), K,
             split_seed (seed of the random shuffle of the folds, fixed)
    Output : the validation error averaged over the K folds (a float)
    """
    P = X_train.shape[0]
    rng = np.random.default_rng(split_seed)
    indici = rng.permutation(P)                                   # random shuffle of the training patterns
    gruppi = np.array_split(indici, K)                            # K folds of (almost) the same size
    errori = []
    for k in range(0, K):
        idx_val = gruppi[k]                                       # fold k = validation
        idx_tr = np.setdiff1d(indici, idx_val)                    # the other K-1 folds = training
        training = (X_train[idx_tr], Y_train[idx_tr])
        validazione = (X_train[idx_val], Y_train[idx_val])
        risultato, omega0, t = train_RBF(training, N, sigma, rho, seed)
        errori.append(E(risultato.x, validazione, N, sigma, 0))   # validation error WITHOUT the penalty
    return np.mean(errori)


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
#     migliore = None
#     errore_migliore = float('inf')
#     for N in grid["N"]:
#         for sigma in grid["sigma"]:
#             for rho in grid["rho"]:
#                 for seed in grid["seed"]:
#                     errore = kfold_cv(X_train, Y_train, N, sigma, rho, seed, K, split_seed)
#                     if errore < errore_migliore:
#                         errore_migliore = errore
#                         migliore = {"N": N, "sigma": sigma, "rho": rho, "seed": seed}
#     return migliore, errore_migliore


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_of_the_function(f, title, path):
    """GIVEN. Saves (does not show) the 3D plot of the approximating function on [-2,2]x[-3,3].
    f : function that takes an array Xg (M, 2) and returns the predictions (M,)
    path : name of the png file, e.g. 'img_12_GroupName.png'"""
    x1 = np.linspace(-2, 2, 100)
    x2 = np.linspace(-3, 3, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Xg = np.column_stack((X1.ravel(), X2.ravel()))
    Z = np.reshape(f(Xg), X1.shape)
    fig = plt.figure()
    ax = plt.axes(projection="3d")
    ax.plot_surface(X1, X2, Z, rstride=1, cstride=1, cmap="plasma")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
