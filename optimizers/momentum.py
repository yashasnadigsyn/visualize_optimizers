import numpy as np 
from models.gabor_model import compute_gradient
from .gradient_descent import backtracking_line_search
## Three variants of momentum
## 1. Mini-batch gradient descent with momentum + line search
## 2. Stochastic gradient descent with momentum + learning rate decay
## 3. Batch gradient descent with momentum + learning rate decay

def momentum_gradient_descent(data, initial_phi, learning_rate, n_epochs, beta):
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs+1))
    phi_iters[:, 0] = phi.flatten()
    
    X = data[0, :]
    y = data[1, :]

    momentum = np.zeros([2,1])
    
    for epoch in range(n_epochs):
        gradient = compute_gradient(X, y, phi)
        momentum = (beta * momentum) + ((1-beta) * gradient)
        step, phi_candidate = backtracking_line_search(X, y, phi, gradient, learning_rate)
        phi = phi_candidate
        phi = phi - (learning_rate * momentum)
        phi_iters[:, epoch+1] = phi.flatten()
    
    return phi, phi_iters

def momentum_stochastic_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size, beta):
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs*data.shape[1]+1))
    phi_iters[:, 0] = phi.flatten()
    
    X = data[0, :]
    y = data[1, :]
    
    momentum = np.zeros([2,1])
    
    for epoch in range(n_epochs):
        decay = 0.01
        lr_epoch = learning_rate / (1.0 + decay * epoch)
        indices = np.random.permutation(data.shape[1])
        for j, i in enumerate(indices):
            gradient = compute_gradient(X[i], y[i], phi)
            momentum = (beta * momentum) + ((1-beta) * gradient)
            phi = phi - (lr_epoch * momentum)
            phi_iters[:, epoch*data.shape[1]+j+1] = phi.flatten()

    return phi, phi_iters

def momentum_mini_batch_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size, beta):
    phi = initial_phi.copy()
    phi_iters = np.zeros((2, n_epochs+1))
    phi_iters[:, 0] = phi.flatten()
    
    X = data[0, :]
    y = data[1, :]
    
    momentum = np.zeros([2,1])
    
    for epoch in range(n_epochs):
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
            gradient = compute_gradient(mini_X, mini_y, phi)
            momentum = (beta * momentum) + ((1-beta) * gradient)
            phi = phi - (lr_epoch * momentum)
            phi_iters[:, epoch+1] = phi.flatten()
    
    return phi, phi_iters
            