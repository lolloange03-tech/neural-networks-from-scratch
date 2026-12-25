"""
functions_3_MLSOLVER.py  --  Question 3: two-block decomposition method (RBF network)

Consider the shallow RBF network with the hyper-parameters (N, sigma, rho) fixed in Question 1.2.  The method alternates
    block 1 (CONVEX):      minimization with respect to the output weights v   (the centers c are fixed)
    block 2 (NON-CONVEX):  minimization with respect to the centers c          (the weights v are fixed)

omega = [ v | c ], so that  v = omega[:N]  and  c = omega[N:]  (reshaped as (N, n), one center per row).

CONVENTIONS: same as Question 1.2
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


# ----------------------------------------------------------------------------------------------
# MODEL: the functions of Question 1.2  (copied from functions_12_MLSOLVER.py: they are identical)
# ----------------------------------------------------------------------------------------------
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
# STARTING POINT: the same function used inside train_RBF of Question 1.2 (same omega0 as in Q1.2)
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


# ----------------------------------------------------------------------------------------------
# BLOCK 1 (CONVEX): the centers are fixed, only the output weights v are optimized
# ----------------------------------------------------------------------------------------------
def rbf_features(X, c, sigma):
    """Outputs of the RBF units for FIXED centers: they do NOT depend on v.
    Inputs : X (P, n), c (N, n), sigma
    Output : Phi (P, N),   Phi[p, j] = phi(||x_p - c_j||)   so that  f(x_p) = (Phi v)_p   """
    distanze = distanze_centri(X, c)             # (P, N): distances ||x_p - c_j||
    return phi(distanze, sigma)


def E_v(v, Phi, Y, rho):
    """Regularized error as a function of v ONLY (the centers c are fixed, hidden inside Phi):
    Inputs : v (N,), Phi (P, N), Y (P,), rho.   Output: scalar
    E_v(v) = 1/(2P) ||Phi v - Y||^2 + rho/2 ||v||^2   (rho/2 ||c||^2 is constant here: same minimizer)"""
    P = Phi.shape[0]
    r = np.dot(Phi, v) - Y                       # residuals (P,)
    return np.dot(r, r) / (2 * P) + rho / 2 * np.dot(v, v)


def grad_E_v(v, Phi, Y, rho):
    """Gradient of E_v with respect to v.  Inputs: as E_v.  Output: array (N,).
    grad E_v(v) = 1/P Phi^T (Phi v - Y) + rho v = Q v + q,   Q = Phi^T Phi / P + rho I,   q = - Phi^T Y / P"""
    P = Phi.shape[0]
    return np.dot(Phi.T, np.dot(Phi, v) - Y) / P + rho * v


def solve_v(Phi, Y, rho, v0):
    """Minimize the convex quadratic E_v and return the optimal v.
    Inputs : Phi (P, N), Y (P,), rho, v0 (N,) starting point
    Output : v_star (N,), info = dictionary with the keys  'message', 'nit', ...
    """
    # E_v is a quadratic function: its Hessian is the constant matrix Q, positive definite (rho > 0),
    # so E_v is strictly convex and its unique global minimizer is the stationary point Q v + q = 0
    P, N = Phi.shape
    I = np.zeros((N, N))
    for j in range(N):                           # identity matrix (N, N): the loop is over the neurons, NOT over the patterns
        I[j, j] = 1.0
    Q = np.dot(Phi.T, Phi) / P + rho * I         # Hessian of E_v (constant)
    res = minimize(E_v, v0, args=(Phi, Y, rho), method="trust-exact", jac=grad_E_v, hess=lambda v, *args: Q,
                   options={"gtol": 1e-10, "maxiter": 1000})
    info = {"message": res.message, "nit": res.nit, "nfev": res.nfev, "njev": res.njev}
    return res.x, info


# ----------------------------------------------------------------------------------------------
# TWO-BLOCK DECOMPOSITION
# ----------------------------------------------------------------------------------------------
def two_blocks(omega0, data_set, E, grad_E, N, sigma, rho,
               tol=None, max_cycles=5000):
    """Two-block decomposition method. One CYCLE = block 1 (convex, v) + block 2 (non-convex, c).
    Gauss-Seidel scheme: exact global minimization in v, approximate (local) minimization in c,
    with an accuracy of the c-block that increases with the cycles; E never increases along the cycles.

    Inputs : omega0      starting point [v0 | c0]
             data_set    (X, Y) = training data
             E, grad_E   the functions of Question 1.2 (they work on ALL the variables omega)
             N, sigma, rho
             tol         stop when ||grad E|| <= tol
             max_cycles  maximum number of cycles

    Output : omega_star, info
             info = dictionary with the keys  'message', 'nit', 'nfev', 'njev', 'time'
    """
    X, Y = data_set
    P, n = X.shape
    v, c = unpack_omega_rbf(omega0, N, n)
    nfev, njev = 0, 0                            # all the evaluations of E and grad_E
    gtol = 1e-2                                  # tolerance of the c-block, tightened at every cycle
    message = "Maximum number of cycles reached"

    start_time = time.time()
    for k in range(1, max_cycles + 1):
        # block 1 (convex): c fixed, trust-exact in v
        Phi = rbf_features(X, c, sigma)
        v, info_v = solve_v(Phi, Y, rho, v)
        nfev += info_v["nfev"]
        njev += info_v["njev"]

        # block 2 (non-convex): v fixed, L-BFGS-B in c with the exact gradient of the block.
        # E_c and grad_E_c are the SAME E and dE/dc of Question 1.2 with v fixed (same formulas as E and grad_E,
        # restricted to the block c): only the components of c are returned by grad_E_c.
        def E_c(c_flat):
            Phi_c = rbf_features(X, np.reshape(c_flat, (N, n)), sigma)     # (P, N)
            r = np.dot(Phi_c, v) - Y                                       # residuals (P,)
            return np.dot(r, r) / (2 * P) + rho / 2 * (np.dot(v, v) + np.dot(c_flat, c_flat))

        def grad_E_c(c_flat):
            cc = np.reshape(c_flat, (N, n))
            Phi_c = rbf_features(X, cc, sigma)                             # (P, N)
            r = np.dot(Phi_c, v) - Y                                       # residuals (P,)
            pesi = np.reshape(r, (P, 1)) * v * Phi_c                       # (P, N): r_p * v_j * phi_pj
            somme_pesi = np.reshape(np.sum(pesi, axis=0), (N, 1))          # (N, 1)
            grad_c = 2 / (P * sigma ** 2) * (np.dot(pesi.T, X) - somme_pesi * cc) + rho * cc     # (N, n)
            return grad_c.flatten()                                        # only the components of c

        res = minimize(E_c, c.flatten(), method="L-BFGS-B", jac=grad_E_c,
                       options={"gtol": gtol, "maxiter": 200})
        c = np.reshape(res.x, (N, n))
        nfev += res.nfev
        njev += res.njev

        # stopping test on ALL the variables
        omega = pack_omega_rbf(v, c)
        njev += 1
        if np.linalg.norm(grad_E(omega, data_set, N, sigma, rho)) <= tol:
            message = "Optimization terminated successfully: ||grad E|| <= tol"
            break

        gtol = max(gtol * 0.5, 1e-7)
    t_opt = time.time() - start_time

    info = {"message": message, "nit": k, "nfev": nfev, "njev": njev, "time": t_opt}
    return omega, info


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_of_the_function(f, title, path):
    """GIVEN. Saves (does not show) the 3D plot of the approximating function on [-2,2]x[-3,3].
    f : function that takes an array Xg (M, 2) and returns the predictions (M,)
    path : name of the png file, e.g. 'img_3_GroupName.png'"""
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
