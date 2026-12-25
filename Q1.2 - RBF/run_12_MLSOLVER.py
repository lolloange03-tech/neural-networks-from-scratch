"""
run_12_MLSOLVER.py  --  Question 1.2 (full minimization, RBF network)
This is the ONLY file executed during the verification: it must print ONLY the 16 requested values,
save the plot as img_12_MLSOLVER.png and must NOT show it.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_12_MLSOLVER import *


# ---------------- data (GIVEN) ----------------
file = "Dataset.csv" # you may change the path if you want to put the dataset in another folder
X, Y = data_extraction(file)

SEED_SPLIT = 2053531          # the SAME matricola used in Question 1.1 (same train/test split everywhere)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=SEED_SPLIT)
training_set = (X_train, Y_train)
test_set = (X_test, Y_test)

# ---------------- hyper-parameters ----------------
N = 50
sigma = 1.0
rho = 1e-5                    # must be in the range [1e-5, 1e-3]
seed = 2053531                # seed of the random starting point (fixed in the code)
tol = 1e-6                    # stopping criterion ||grad E||_inf <= tol (gtol of L-BFGS-B)
maxiter = 10000               # maximum number of iterations of the solver (maxfun = 2*maxiter)

# ---------------- grid search (DEVELOPMENT ONLY) ----------------
# The grid search must NOT be executed in the submitted code: keep these lines commented.
# grid = {"N": [10, 20, 30, 40, 50], "sigma": [0.5, 0.75, 1.0, 1.25, 1.5], "rho": [1e-5, 1e-4, 1e-3], "seed": [2053531]}
# print(grid_search(X_train, Y_train, grid))

# ---------------- training ----------------
# train the RBF network: res = result of the solver, omega0 = starting point, t_opt = time spent in the solver
# (omega_star = res.x is the optimal point)
res, omega0, t_opt = train_RBF(training_set, N, sigma, rho, seed, tol=tol, maxiter=maxiter)
omega_star = res.x

# ---------------- output ----------------
# Labels and order are fixed: do not change them and do not add other prints.
# A value that your method cannot provide must be printed as the text Not Available.
print("1. Number of neurons N:", N)
print("2. rho:", rho)
print("3. sigma:", sigma)
print("4. Other hyper-parameters:", "seed={}, tol(gtol)={}, ftol=1e-12, maxiter={}".format(seed, tol, maxiter))
print("5. Optimization solver:", "L-BFGS-B")
print("6. Returned message:", res.message)
print("7. Function value in the starting point:", E(omega0, training_set, N, sigma, rho))
print("8. Function value in the optimal point:", res.fun)
print("9. Gradient norm in the starting point:", np.linalg.norm(grad_E(omega0, training_set, N, sigma, rho)))
print("10. Gradient norm in the optimal point:", np.linalg.norm(grad_E(omega_star, training_set, N, sigma, rho)))
print("11. Number of iterations:", res.nit)
print("12. Number of function evaluations:", res.nfev)
print("13. Number of gradient evaluations:", res.njev)
print("14. Time for optimizing the network:", t_opt)
print("15. Training error:", E(omega_star, training_set, N, sigma, 0))
print("16. Test error:", E(omega_star, test_set, N, sigma, 0))

# ---------------- plot (GIVEN) ----------------
plot_of_the_function(lambda Xg: RBF(omega_star, Xg, N, sigma), "RBF - Q1.2",  "img_12_MLSOLVER.png")
