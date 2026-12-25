"""
functions_2_MLSOLVER.py  --  Question 2: Extreme Learning for the shallow MLP

Use the values of N, sigma, rho fixed in Question 1.1.

Functions marked GIVEN are already written: do not modify them.
All the other functions were written by the group.

Do NOT change names, arguments and output shapes.

CONVENTIONS: same as Question 1.1
  * X is a matrix (P, n), one row per pattern;  Y is an array (P,);  data_set = (X, Y).
  * omega = [ v | W | b ]  with v (N,), W (N, n) flattened row by row, b (N,).
  * Z = g(X W^T + b) is the (P, N) matrix of the outputs of the hidden layer (one row per pattern).
"""

import numpy as np
import pandas as pd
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
# MODEL: same functions as in Question 1.1  (copied from functions_11_MLSOLVER.py: they are identical)
# ----------------------------------------------------------------------------------------------
def g(t, sigma):
    """Activation function g(t; sigma) = tanh(sigma * t). 
    Input t: array of any shape.  Output: array with the same shape as t."""
    return np.tanh(sigma * t)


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


# ----------------------------------------------------------------------------------------------
# EXTREME LEARNING
# ----------------------------------------------------------------------------------------------
def random_hidden_layer(N, n, seed, low, high):
    """Random choice of the hidden layer ('definitions by hand' are NOT accepted).

    Inputs : N neurons, n inputs, seed (fixed, for reproducibility), [low, high] range of the random values
    Output : W (N, n), b (N,)   uniform in [low, high)
    """
    np.random.seed(seed)
    W = np.random.uniform(low, high, size=(N, n))
    b = np.random.uniform(low, high, size=N)
    return W, b


def output_hidden_layer(X, W, b, sigma):
    """Outputs of the hidden layer, which do NOT depend on v (all the patterns at once, no loop):
    Inputs : X (P, n), W (N, n), b (N,), sigma
    Output : Z (P, N),  Z[p, j] = g(w_j^T x^p + b_j)
    """
    t = np.dot(X, W.T) + b  # (P, N): b (N,) is broadcast along the rows
    Z = g(t, sigma)  # (P, N)
    return Z


def E_v(v, Z, Y, rho):
    """Regularized error as a function of v ONLY (W and b are fixed, hidden inside Z):
            E_v(v) = 1/(2P) * || Z v - Y ||^2  +  rho/2 * ||v||^2
    It differs from E(omega), with omega = [v | W | b], only by the constant rho/2 * (||W||^2 + ||b||^2),
    which does not depend on v.
    Inputs : v (N,), Z (P, N), Y (P,), rho.   Output: scalar"""
    P = Y.shape[0]
    f = np.dot(Z, v)  # (P,)
    MSE = np.sum((f - Y) ** 2) / (2 * P)
    penalty = (rho / 2) * np.sum(v ** 2)
    error = MSE + penalty
    return error


def grad_E_v(v, Z, Y, rho):
    """Gradient of E_v with respect to v ONLY:  grad E_v(v) = 1/P * Z^T (Z v - Y) + rho * v
    Inputs: as E_v.  Output: array (N,)."""
    P = Y.shape[0]
    e = np.dot(Z, v) - Y  # (P,)
    grad = np.dot(Z.T, e) / P + rho * v  # (N,)
    return grad


def solve_v(Z, Y, rho, v0):
    """Minimize the convex quadratic E_v and return the optimal v.

    E_v is a quadratic function of v:  E_v(v) = 1/2 v^T Q v + c^T v + constant, with
            Q = 1/P * Z^T Z + rho * I   (N, N)  symmetric positive definite (rho > 0)
            c = -1/P * Z^T Y            (N,)
    so grad E_v(v) = Q v + c and the minimum is the solution of the linear system  Q v = -c,
    solved in one shot with np.linalg.lstsq (the linear system gives the exact minimum,
    an iterative method needs many iterations to reach it).

    Inputs : Z (P, N), Y (P,), rho, v0 (N,) starting point (used only if the method needs one:
             lstsq is NOT iterative, so v0 is not used)
    Output : v_star (N,),
             info : dictionary with the keys 'message', 'nit', 'nfev', 'njev':
                    lstsq does not return them, so they are 'Not Available'
    """
    P = Z.shape[0]
    N = Z.shape[1]
    I = np.zeros((N, N))
    for j in range(N):  # identity matrix (N, N): the loop is over the neurons, NOT over the patterns
        I[j, j] = 1.0
    Q = np.dot(Z.T, Z) / P + rho * I  # (N, N)
    c = -np.dot(Z.T, Y) / P  # (N,)
    v_star, residuals, rank, sing_values = np.linalg.lstsq(Q, -c, rcond=None)   # NOTE the minus sign: Q v + c = 0
    info = {'message': 'Not Available',
            'nit': 'Not Available',
            'nfev': 'Not Available',
            'njev': 'Not Available'}
    return v_star, info


def extreme_learning(data_set, N, sigma, rho, seed, low, high):
    """Extreme Learning.
    Inputs : data_set = (X, Y) = training data; N, sigma, rho; seed; [low, high] range of the random hidden layer
    Output : omega_star = [v_star | W | b]   (full vector, so that MLP / E can be reused)
             omega0     = [v0 | W | b]       (starting point; v0 = the starting point you gave to solve_v)
             info       = dictionary returned by solve_v
             t_opt      = seconds spent in the optimization of v only (random generation and
                          construction of Z excluded)
    """
    X, Y = data_set
    n = X.shape[1]
    W, b = random_hidden_layer(N, n, seed, low, high)
    Z = output_hidden_layer(X, W, b, sigma)  # (P, N): computed once, it does not depend on v
    v0 = np.zeros(N)  # reference starting point (lstsq does not need it): E_v and its gradient are evaluated here

    t0 = time.time()  # time of the solver only
    v_star, info = solve_v(Z, Y, rho, v0)
    t_opt = time.time() - t0

    omega_star = pack_omega_mlp(v_star, W, b)
    omega0 = pack_omega_mlp(v0, W, b)
    return omega_star, omega0, info, t_opt


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_of_the_function(f, title, path):
    """GIVEN. Saves (does not show) the 3D plot of the approximating function on [-2,2]x[-3,3].
    f : function that takes an array Xg (M, 2) and returns the predictions (M,)
    path : name of the png file, e.g. 'img_2_GroupName.png'"""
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
