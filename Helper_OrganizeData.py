import os, sys
import numpy as np

# --- normalization ----

def data_matrix_normalization(X_tr, X_te, use_both = False):
    if use_both:
        X_all = np.vstack([X_tr, X_te])
        X_mu = X_all.mean(axis = 0)
        X_std = X_all.std(axis = 0) + 1e-12
    else:
        X_mu  = X_tr.mean(axis=0)
        X_std = X_tr.std(axis=0) + 1e-12
        
    X_train = (X_tr - X_mu) / X_std
    X_test  = (X_te - X_mu) / X_std
    return X_train, X_test, X_mu, X_std

def inverse_data_matrix_normalization(X_norm, X_mu, X_std):
    """
    Invert the normalization done by data_matrix_normalization().

    Parameters
    ----------
    X_norm : np.ndarray
        Normalized data (e.g., predictions, standardized states)
    X_mu : np.ndarray
        Mean of training data used in normalization (shape = [d_x])
    X_std : np.ndarray
        Standard deviation of training data used in normalization (shape = [d_x])
    """
    return X_norm * X_std + X_mu

# Chronological validation split on TRAIN (last 20% for val)
# ------------------------------------------------------------
def data_split(X, alpha): # assume data matrix X is organized as Sample size by dimension of each sample
    n = X.shape[0] 
    n_val = max(1, int(alpha * n)) 
    idx_tr = np.arange(0, n - n_val)   # first alpha%
    idx_va = np.arange(n - n_val, n)   # last  alpha%
    return X[idx_tr], X[idx_va], idx_tr, idx_va # return X_training, X_Validation in order

