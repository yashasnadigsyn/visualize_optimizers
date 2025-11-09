import numpy as np
from models.gabor_model import compute_loss, model

def random_local_search(data, n_searches, initial_phi, step_size):
    # Data
    x = data[0, :]
    y = data[1, :]

    # Initialize current and best from initial_phi (ensure shape and dtype)
    phi_current = initial_phi.copy().astype(float)
    current_loss = compute_loss(x, y, model, phi_current)
    best_phi = phi_current.copy()
    best_loss = current_loss

    # Record path (start with the initial point)
    phi_iters = np.zeros((2, n_searches))
    phi_iters[:, 0] = phi_current.flatten()

    for i in range(1, n_searches):
        # Gaussian local step (no bounds/clamping)
        step = np.random.randn(2, 1) * step_size
        phi_candidate = phi_current + step

        loss = compute_loss(x, y, model, phi_candidate)

        # Accept only if improved
        if loss < current_loss:
            phi_current = phi_candidate
            current_loss = loss
            if loss < best_loss:
                best_loss = loss
                best_phi = phi_candidate

        # Record current (accepted) position
        phi_iters[:, i] = phi_current.flatten()

    return phi_iters, best_phi
       