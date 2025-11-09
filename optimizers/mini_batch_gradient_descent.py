import numpy as np
from models.gabor_model import compute_gradient

def mini_batch_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size):
    ## mini batch gradient descent updates gradient for every batch of data points
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs+1))
    phi_iters[:, 0] = phi.flatten()

    X = data[0, :]
    y = data[1, :]
    
    for epoch in range(n_epochs):
        # Per-epoch learning rate decay (gentle)
        decay = 0.01
        lr_epoch = learning_rate / (1.0 + decay * epoch)
        n = X.shape[0]
        indices = np.random.permutation(n)
        shuffled_X = X[indices]
        shuffled_y = y[indices]

        num_batches = int(np.ceil(n/batch_size)) 
        for batch in range(num_batches):
            start_idx = batch * batch_size
            end_idx = min((batch + 1) * batch_size, n)
            mini_X = shuffled_X[start_idx:end_idx]
            mini_y = shuffled_y[start_idx:end_idx]
            gradient = compute_gradient(mini_X, mini_y, phi) / len(mini_X)
            phi = phi - lr_epoch * gradient
            phi_iters[:, epoch+1] = phi.flatten()
    return phi, phi_iters