"""
run_11_MLSOLVER.py  --  Question 1.1 (full minimization, MLP)
This is the ONLY file executed during the verification: it must print ONLY the 16 requested values,
save the plot as img_11_MLSOLVER.png and must NOT show it.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_11_MLSOLVER import *

# ---------------- data (GIVEN) ----------------
file = "Dataset.csv" # you may change the path if you want to put the dataset in another folder
X, Y = data_extraction(file)

SEED_SPLIT = 2053531          # matricola number of a group member (seed of the random split)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=SEED_SPLIT)
training_set = (X_train, Y_train)      
test_set = (X_test, Y_test)

# ---------------- hyper-parameters ----------------
# Values found with grid_search + 5-fold cross-validation (kfold_cv in the functions file),
# run on the TRAINING set only (the test set is never used for the selection).
# Validation error = E(..., rho=0): the penalty is not part of the validation error.
# Selected by the lowest mean validation error (output of grid_search): N=40, sigma=3.5, rho=1e-5
N = 40
sigma = 3.5
rho = 1e-5                    # must be in the range [1e-5, 1e-3]
seed = 2053531                # seed of the random starting point (fixed in the code)
tol = 2e-5                    # stopping criterion ||grad E||_inf <= tol (gtol of L-BFGS-B)
                              # (with tol = 1e-5 the solver needs more than 10000 iterations: 2e-5 stops it earlier,
                              #  by stationarity, with almost the same training and test errors)
maxiter = 10000               # maximum number of iterations of the solver
maxfun = 12000                # maximum number of function evaluations of the solver (must be >= maxiter)  
# ---------------- grid search (DEVELOPMENT ONLY) ----------------
# The grid search must NOT be executed in the submitted code: keep these lines commented.
# Final grid (144 configurations, K = 5 folds, split_seed = 0, starting-point seed = 2053531,
# solver settings: gtol = 1e-5 (tol of kfold_cv), ftol = 1e-12, maxiter = 10000):
#   N     in {10, 15, 20, 30, 40, 50}
#   sigma in {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5}
#   rho   in {1e-5, 1e-4, 1e-3}
# History: the first grids had sigma <= 1.5 and then sigma <= 3.0; each time the best sigma was the
# upper limit of the grid, so the grid was extended upwards. In the final grid the best sigma (3.5)
# and the best N (40) are INSIDE the grid. rho = 1e-5 is the lower limit allowed by the assignment
# (best value for every N, sigma: once the solver really converges, a smaller penalty fits better).
# Best 5: (N=40, sigma=3.5, rho=1e-5) val=1.68e-4; (N=40, sigma=3.0, rho=1e-5) val=2.34e-4;
#         (N=40, sigma=4.0, rho=1e-5) val=2.99e-4; (N=40, sigma=1.5, rho=1e-5) val=3.07e-4;
#         (N=40, sigma=2.5, rho=1e-5) val=3.15e-4
# Best with rho=1e-4: (N=30, sigma=4.0) val=7.38e-4;  best with rho=1e-3: (N=40, sigma=4.0) val=3.52e-3
# grid = {"N": [10, 15, 20, 30, 40, 50], "sigma": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
#         "rho": [1e-5, 1e-4, 1e-3], "seed": [2053531]}
# print(grid_search(X_train, Y_train, grid))
# ---------------- training ----------------
# train the MLP: res = result of the solver, omega0 = starting point, t_opt = time spent in the solver
# (omega_star = res.x is the optimal point)
res, omega0, t_opt = train_MLP(training_set, N, sigma, rho, seed, tol=tol, maxiter=maxiter, maxfun=maxfun)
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
print("15. Training error:", E(omega_star, training_set, N, sigma, 0.0))
print("16. Test error:", E(omega_star, test_set, N, sigma, 0.0))

# ---------------- plot (GIVEN) ----------------
plot_of_the_function(lambda Xg: MLP(omega_star, Xg, N, sigma), "MLP - Q1.1", "img_11_MLSOLVER.png" )
