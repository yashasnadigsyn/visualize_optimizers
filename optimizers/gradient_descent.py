import numpy as np
from models.gabor_model import compute_gradient, compute_loss, model

def gradient_descent(data, initial_phi, learning_rate, n_epochs):
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs+1))
    phi_iters[:, 0] = phi.flatten()

    for epoch in range(n_epochs):
        gradient = compute_gradient(data[0,:], data[1,:], phi)
        # Perform backtracking line search starting from the provided learning_rate
        step, phi_candidate = backtracking_line_search(data[0,:], data[1,:], phi, gradient, learning_rate)
        phi = phi_candidate
        phi_iters[:, epoch+1] = phi.flatten()
    
    return phi, phi_iters

def backtracking_line_search(data_x, data_y, phi, gradient, init_lr, c=1e-4, rho=0.5, min_step=1e-12, max_iter=50):
    """
    Backtracking line search to find step size that satisfies Armijo condition.
    """
    current_loss = compute_loss(data_x, data_y, model, phi)
    step = float(init_lr)
    grad_norm_sq = float(np.sum(gradient * gradient))
    best_phi = phi
    for _ in range(max_iter):
        candidate_phi = phi - step * gradient
        candidate_loss = compute_loss(data_x, data_y, model, candidate_phi)
        if candidate_loss <= current_loss - c * step * grad_norm_sq:
            best_phi = candidate_phi
            break
        step *= rho
        if step < min_step:
            # Step became too small; accept the last candidate
            best_phi = candidate_phi
            break
    return step, best_phi
