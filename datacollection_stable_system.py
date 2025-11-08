# data_collect_vdp.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

rng1 = np.random.default_rng(seed=100)
rng2 = np.random.default_rng(seed=90)
def vdp(t, y, mu):
    x, xdot = y
    return [xdot, mu * (1 - x**2) * xdot - x]

def get_initial_states(n_samples, x_min=-1.5, x_max=1.5, v_min=-1.5, v_max=1.5, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    x0 = rng.uniform(x_min, x_max, n_samples)
    v0 = rng.uniform(v_min, v_max, n_samples)
    return list(zip(x0, v0))

# ----------------- parameters -----------------
mu = -1.0
t_start, t_end, time_step = 0.0, 10.0, 0.2
t_eval = np.arange(t_start, t_end + 1e-12, time_step)
T_cut = 8.0
T_cutoff = int(np.round(T_cut / time_step))

# >>> pick how many trajectories you want for train & test <<<
n_inits_train = 8
n_inits_test  = 6

inits_train = get_initial_states(n_inits_train, rng=rng1)
inits_test  = get_initial_states(n_inits_test,  rng=rng2)

# ----------------- simulate helper -----------------
def simulate_set(inits, mu, t_eval, T_cutoff):
    n = len(inits)
    X = np.zeros((n, T_cutoff, 2))  # (n_traj, T, 2)
    for i, (x0, v0) in enumerate(inits):
        sol = solve_ivp(lambda t, y: vdp(t, y, mu),
                        (t_eval[0], t_eval[-1]),
                        [x0, v0],
                        t_eval=t_eval, rtol=1e-8, atol=1e-10, max_step=0.05)
        x, xdot = sol.y
        # print(x.shape)
        # print(T_cutoff)
        # a = x[:T_cutoff]
        # b = X[i,:,0]
        # print(a.shape)
        # print(b.shape)
        X[i, :, 0] = x[:T_cutoff]
        X[i, :, 1] = xdot[:T_cutoff]
    return X

# ----------------- simulate & store -----------------
X_train = simulate_set(inits_train, mu, t_eval, T_cutoff)   # (n_traj_train, T, 2)
X_test  = simulate_set(inits_test,  mu, t_eval, T_cutoff)   # (n_traj_test,  T, 2)
t_grid  = t_eval[:T_cutoff]

# quick visualization of training set
plt.figure(figsize=(6,5))
for i in range(X_train.shape[0]):
    sc = plt.scatter(X_train[i,:,0], X_train[i,:,1], c=t_grid, cmap="plasma", s=2, alpha=0.7)
plt.colorbar(sc, label="Time (s)")
plt.xlabel("x"); plt.ylabel("ẋ"); plt.title(f"Training trajectories (μ={mu})")
plt.axis("equal"); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(f"train_trajectories_mu_{mu}.png", dpi=300, bbox_inches="tight")
plt.show()

# ----------------- per-trajectory snapshot pairs for TRAIN ONLY -----------------
# If you want X0/X1 for training downstream convenience:
X0_list, X1_list = [], []
for i in range(X_train.shape[0]):
    Xi = X_train[i]                  # (T, 2)
    X0_list.append(Xi[:-1])          # (T-1, 2)
    X1_list.append(Xi[1:])           # (T-1, 2)
X0_train = np.vstack(X0_list)        # ((T-1)*n_traj_train, 2)
X1_train = np.vstack(X1_list)

# ----------------- save everything -----------------
np.save("X_train.npy", X_train)           # (n_traj_train, T, 2)
np.save("X_test.npy",  X_test)            # (n_traj_test,  T, 2)
np.save("X0_train.npy", X0_train)         # ((T-1)*n_traj_train, 2)
np.save("X1_train.npy", X1_train)         # ((T-1)*n_traj_train, 2)
np.save("t_grid.npy", t_grid)             # (T,)
np.save("time_step.npy", time_step)
np.save("mu.npy", mu)

print("Saved:")
print("  X_train.shape =", X_train.shape)
print("  X_test.shape  =", X_test.shape)
print("  X0_train.shape =", X0_train.shape)
print("  X1_train.shape =", X1_train.shape)
