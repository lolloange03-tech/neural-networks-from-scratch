"""
run_3_MLSOLVER.py  --  Question 3 (two-block decomposition, RBF network)
This is the ONLY file executed during the verification: it must print ONLY the 16 requested values,
save the plot as img_3_MLSOLVER.png and must NOT show it.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_3_MLSOLVER import *

# ---------------- data (GIVEN) ----------------
file = "Dataset.csv" # you may change the path if you want to put the dataset in another folder
X, Y = data_extraction(file)

SEED_SPLIT = 2053531          # the SAME matricola used in Question 1 (same train/test split everywhere)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=SEED_SPLIT)
training_set = (X_train, Y_train)
test_set = (X_test, Y_test)

# ---------------- hyper-parameters ----------------
N = 50                     # the values fixed in Question 1.2
sigma = 1.0
rho = 1e-5
seed = 2053531             # seed of the random starting point (fixed in the code)
tol = 5e-5                 # stop when ||grad E|| (all the variables) <= tol
max_cycles = 5000          # maximum number of cycles (block 1 + block 2)

# ---------------- training ----------------
# random starting point omega0: the same function and the same seed used by train_RBF in Question 1.2,
# so the two-block method starts from the SAME omega0 as the full minimization of Question 1.2
omega0 = starting_point_rbf(X_train, N, seed)

omega_star, info = two_blocks(omega0, training_set, E, grad_E, N, sigma, rho, tol=tol, max_cycles=max_cycles)

other = ("seed = %d, tol ||grad E|| = %g, max cycles = %d, c-block gtol from 0.01 to 1e-07 (x0.5 per cycle), "
         "max L-BFGS-B iterations per c-block = 200, v-block trust-exact gtol = 1e-10" % (seed, tol, max_cycles))

# ---------------- output ----------------
# Labels and order are fixed: do not change them and do not add other prints.
print("1. Number of neurons N:", N)
print("2. rho:", rho)
print("3. sigma:", sigma)
print("4. Other hyper-parameters:", other)
print("5. Optimization solver:", "block v: trust-exact (scipy.optimize.minimize) with exact gradient and Hessian; block c: L-BFGS-B with exact gradient")
print("6. Returned message:", info["message"])
print("7. Function value in the starting point:", E(omega0, training_set, N, sigma, rho))
print("8. Function value in the optimal point:", E(omega_star, training_set, N, sigma, rho))
print("9. Gradient norm in the starting point:", np.linalg.norm(grad_E(omega0, training_set, N, sigma, rho)))
print("10. Gradient norm in the optimal point:", np.linalg.norm(grad_E(omega_star, training_set, N, sigma, rho)))
print("11. Number of iterations (cycles of the decomposition):", info["nit"])
print("12. Number of function evaluations (total):", info["nfev"])
print("13. Number of gradient evaluations (total):", info["njev"])
print("14. Time for optimizing the network:", info["time"])
print("15. Training error:", E(omega_star, training_set, N, sigma, 0))
print("16. Test error:", E(omega_star, test_set, N, sigma, 0))

# ---------------- plot (GIVEN) ----------------
plot_of_the_function(lambda Xg: RBF(omega_star, Xg, N, sigma), "Two-block decomposition - Q3", "img_3_MLSOLVER.png")
