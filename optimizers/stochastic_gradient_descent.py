import numpy as np
from models.gabor_model import compute_gradient

def stochastic_gradient_descent(data, initial_phi, learning_rate, n_epochs):
    ## stochastic gradient descent updates gradient for every data point
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs*data.shape[1]+1))
    phi_iters[:, 0] = phi.flatten()

    for epoch in range(n_epochs):
        # Per-epoch learning rate decay (gentle)
        decay = 0.01
        lr_epoch = learning_rate / (1.0 + decay * epoch)
        indices = np.random.permutation(data.shape[1])
        for j, i in enumerate(indices):
            gradient = compute_gradient(data[0,i], data[1,i], phi)
            phi = phi - lr_epoch * gradient
            phi_iters[:, epoch*data.shape[1]+j+1] = phi.flatten()
    
    return phi, phi_iters
