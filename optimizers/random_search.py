import numpy as np
from models.gabor_model import compute_loss, model

def random_search(data, n_searches, initial_phi, sigma=1.0):
    best_loss = float("inf")
    best_phi = None
    # Store initial point + sampled parameters for plotting path: shape (2, n_searches + 1)
    phi_iters = np.zeros((2, n_searches + 1))

    x = data[0, :]
    y = data[1, :]

    loss = compute_loss(x, y, model, initial_phi)
    phi_iters[:, 0] = initial_phi.flatten()

    for i in range(1, n_searches + 1):
        # Zero-mean Gaussian sampling with given scale (no bounds)
        phi = np.random.randn(2, 1) * sigma


        loss = compute_loss(x, y, model, phi)
        phi_iters[:, i] = phi.flatten()

        if loss < best_loss:
            best_loss = loss
            best_phi = phi

    return phi_iters, best_phi