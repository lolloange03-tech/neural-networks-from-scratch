"""
run_2_MLSOLVER.py  --  Question 2 (Extreme Learning, MLP)
This is the ONLY file executed during the verification: it must print ONLY the 16 requested values
(in this order), save the plot as img_2_MLSOLVER.png and must NOT show it.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_2_MLSOLVER import *

# ---------------- data (GIVEN) ----------------
file = "Dataset.csv" # you may change the path if you want to put the dataset in another folder
X, Y = data_extraction(file)

SEED_SPLIT = 2053531          # the SAME matricola used in Question 1 (same train/test split everywhere)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=SEED_SPLIT)
training_set = (X_train, Y_train)
test_set = (X_test, Y_test)

# ---------------- hyper-parameters ----------------
# N, sigma, rho: the values fixed in Question 1.1 (grid search + 5-fold cross-validation on the training set).
N = 40
sigma = 3.5
rho = 1e-5                    # must be in the range [1e-5, 1e-3]
# Multistart: the random choice of (W, b) is repeated n_starts times; run k uses the seed base_seed + k.
# Range of (W, b): tested [-r, r] with r in {0.25, 0.5, 1, 1.5, 2, 3}, comparing the regularized TRAINING error
# E(omega) of the best run (the test set is never used for the choice): r = 0.5 gave the lowest one. With larger ranges
# sigma * (w^T x + b) is large, tanh saturates and the error grows.
# n_starts: with 200 starts the best run is the same as with 50 (k = 18), so 50 starts are enough.
n_starts = 50                 # number of times the random choice of (W, b) is repeated (multistart)
low, high = -0.5, 0.5         # range of the random values of (W, b)
base_seed = 2053531           # matricola number of a group member: the seed of run k is base_seed + k

# ---------------- training: multistart ----------------
# For every run k: random (W, b) with seed base_seed + k, then the optimal v (linear system, see solve_v).
# The best run is the one with the lowest regularized TRAINING error E(omega) (the test set is not used).
# With these settings the best run is k = 18, i.e. seed = base_seed + 18 = 2053549.
times = np.zeros(n_starts)                   # optimization time of each run
for k in range(n_starts):
    omega_k, omega0_k, info_k, t_k = extreme_learning(training_set, N, sigma, rho, base_seed + k, low, high)
    times[k] = t_k
    E_k = E(omega_k, training_set, N, sigma, rho)
    if k == 0 or E_k < best_E:               # the first run is the first "best"; then keep the lowest E
        best_E = E_k
        omega_star, omega0, info = omega_k, omega0_k, info_k
t_total = np.sum(times)                      # overall time (sum of all the runs)
t_mean = t_total / n_starts                  # average time per run


# gradient (with respect to v, the only variables optimized) in the starting and in the final point
v0, v_star = unpack_omega_mlp(omega0, N)[0], unpack_omega_mlp(omega_star, N)[0]
_, W_star, b_star = unpack_omega_mlp(omega_star, N)               # (W, b) are the same in omega0 and omega_star
Z_train = output_hidden_layer(X_train, W_star, b_star, sigma)

# ---------------- output ----------------
# Labels and order are fixed: do not change them and do not add other prints.
# A value that your method cannot provide must be printed as the text Not Available.
# 6, 11, 12, 13: Not Available, because np.linalg.lstsq is a DIRECT method (it solves the linear system
#                in one shot): it has no iterations, it never evaluates E_v or its gradient, it returns no message.
# 7-10: E_v and its gradient with respect to v (the function minimized), in v0 = 0 and in v_star.
#       E_v differs from E(omega) only by the constant rho/2 * (||W||^2 + ||b||^2), fixed once (W, b) are drawn.
# 14: time of the solver only (random generation of (W, b) and construction of Z excluded).
# 15-16: training and test errors without the regularization term (rho = 0), as required.
print("1. Number of neurons N:", N)
print("2. rho:", rho)
print("3. sigma:", sigma)
print("4. Other hyper-parameters:", "n_starts = {}, W and b uniform in [{}, {}], seed of run k = {} + k, v0 = 0".format(n_starts, low, high, base_seed))
print("5. Optimization solver:", "np.linalg.lstsq (linear system Q v = -c, exact minimum of the convex quadratic E(v))")
print("6. Returned message:", info["message"])
print("7. Function value in the starting point:", E_v(v0, Z_train, Y_train, rho))
print("8. Function value in the optimal point:", E_v(v_star, Z_train, Y_train, rho))
print("9. Gradient norm in the starting point:", np.linalg.norm(grad_E_v(v0, Z_train, Y_train, rho)))
print("10. Gradient norm in the optimal point:", np.linalg.norm(grad_E_v(v_star, Z_train, Y_train, rho)))
print("11. Number of iterations:", info["nit"])
print("12. Number of function evaluations:", info["nfev"])
print("13. Number of gradient evaluations:", info["njev"])
print("14. Time for optimizing the network (total over the runs, average per run):", "{} s, {} s".format(t_total, t_mean))
print("15. Training error:", E(omega_star, training_set, N, sigma, 0.0))
print("16. Test error:", E(omega_star, test_set, N, sigma, 0.0))

# ---------------- plot (GIVEN) ----------------
plot_of_the_function(lambda Xg: MLP(omega_star, Xg, N, sigma), "MLP - Extreme Learning - Q2", "img_2_MLSOLVER.png")
