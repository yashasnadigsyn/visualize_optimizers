import numpy as np

from data.gabor_data import data
from models.gabor_model import model
from utils.plotting import draw_loss_function, draw_model

from optimizers import gradient_descent, random_search, random_local_search, \
stochastic_gradient_descent, mini_batch_gradient_descent, momentum, \
nesterov_momentum

# Initialize the parameters and draw the model
initial_phi = np.zeros((2,1))
initial_phi[0] = 2.7 # Horizontal offset
initial_phi[1] = 9.5 # Frequency

# Gradient Descent
learning_rate = 0.3
n_epochs = 100
phi_final_gd, phi_iters_gd = gradient_descent.gradient_descent(data, initial_phi, learning_rate, n_epochs)
draw_loss_function(data, phi_iters=phi_iters_gd, title="Gradient Descent")
draw_model(data, phi_final_gd, "Final parameters after Gradient Descent")

# Random Search
n_searches = 100
phi_iters_rs, phi_final_rs = random_search.random_search(data=data, n_searches=n_searches, initial_phi=initial_phi)
draw_loss_function(data, phi_iters=phi_iters_rs, title="Random Search")
draw_model(data, phi_final_rs, "Final parameters after Random Search")

# Random Local Search
n_searches = 100
step_size=0.3
phi_iters_rls, phi_final_rls = random_local_search.random_local_search(data=data, n_searches=n_searches, initial_phi=initial_phi, step_size=step_size)
draw_loss_function(data, phi_iters=phi_iters_rls, title="Random Local Search")
draw_model(data, phi_final_rls, "Final parameters after Random Local Search")

# Stochastic Gradient Descent
learning_rate = 0.7
n_epochs = 100
phi_final_sgd, phi_iters_sgd = stochastic_gradient_descent.stochastic_gradient_descent(data, initial_phi, learning_rate, n_epochs)
draw_loss_function(data, phi_iters=phi_iters_sgd, title="Stochastic Gradient Descent")
draw_model(data, phi_final_sgd, "Final parameters after Stochastic Gradient Descent")

# Mini Batch Gradient Descent
learning_rate = 0.7
n_epochs = 100
batch_size=3
phi_final_mbgd, phi_iters_mbgd = mini_batch_gradient_descent.mini_batch_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size=batch_size)
draw_loss_function(data, phi_iters=phi_iters_mbgd, title="Mini Batch Gradient Descent")
draw_model(data, phi_final_mbgd, "Final parameters after Mini Batch Gradient Descent")

# Momentum Stochastic Gradient Descent
learning_rate = 0.7
n_epochs = 100
batch_size=3
beta=0.6
phi_final_mgd, phi_iters_mgd = momentum.momentum_stochastic_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size=batch_size, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_mgd, title="Momentum Stochastic Gradient Descent")
draw_model(data, phi_final_mgd, "Final parameters after Momentum Stochastic Gradient Descent")

# Momentum Mini Batch Gradient Descent
learning_rate = 0.7
n_epochs = 100
batch_size=3
beta=0.6
phi_final_mmbgd, phi_iters_mmbgd = momentum.momentum_mini_batch_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size=batch_size, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_mmbgd, title="Momentum Mini Batch Gradient Descent")
draw_model(data, phi_final_mmbgd, "Final parameters after Momentum Mini Batch Gradient Descent")

# Momentum Gradient Descent
learning_rate = 0.3
n_epochs = 100
beta=0.6
phi_final_mgd, phi_iters_mgd = momentum.momentum_gradient_descent(data, initial_phi, learning_rate, n_epochs, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_mgd, title="Momentum Gradient Descent")
draw_model(data, phi_final_mgd, "Final parameters after Momentum Gradient Descent")

# Nesterov Stochastic Gradient Descent
learning_rate = 0.7
n_epochs = 100
batch_size=3
beta=0.6
phi_final_nsgd, phi_iters_nsgd = nesterov_momentum.nesterov_stochastic_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size=batch_size, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_nsgd, title="Nesterov Stochastic Gradient Descent")
draw_model(data, phi_final_nsgd, "Final parameters after Nesterov Stochastic Gradient Descent")

# Nesterov Mini Batch Gradient Descent
learning_rate = 0.7
n_epochs = 100
batch_size=3
beta=0.6
phi_final_nmgbgd, phi_iters_nmgbgd = nesterov_momentum.nesterov_mini_batch_gradient_descent(data, initial_phi, learning_rate, n_epochs, batch_size=batch_size, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_nmgbgd, title="Nesterov Mini Batch Gradient Descent")
draw_model(data, phi_final_nmgbgd, "Final parameters after Nesterov Mini Batch Gradient Descent")

# Nesterov Gradient Descent
learning_rate = 0.3
n_epochs = 100
beta=0.6
phi_final_ngd, phi_iters_ngd = nesterov_momentum.nesterov_gradient_descent(data, initial_phi, learning_rate, n_epochs, beta=beta)
draw_loss_function(data, phi_iters=phi_iters_ngd, title="Nesterov Gradient Descent")
draw_model(data, phi_final_ngd, "Final parameters after Nesterov Gradient Descent")
