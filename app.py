import streamlit as st
import numpy as np
import plotly.graph_objects as go

from data.gabor_data import data
from models.gabor_model import model, compute_loss

from optimizers import (
    gradient_descent,
    random_search,
    random_local_search,
    stochastic_gradient_descent,
    mini_batch_gradient_descent,
    momentum,
    nesterov_momentum,
)

# -------------------------------
# Helpers
# -------------------------------
@st.cache_data(show_spinner=False)
def compute_loss_grid(data_array, offsets=(-10.0, 10.0), freqs=(2.5, 22.5), step=0.1):
    """Compute loss values over a mesh grid for visualization."""
    offsets_vals = np.arange(offsets[0], offsets[1], step)
    freqs_vals = np.arange(freqs[0], freqs[1], step)
    offsets_mesh, freqs_mesh = np.meshgrid(offsets_vals, freqs_vals)
    loss_mesh = np.zeros_like(freqs_mesh, dtype=float)

    x = data_array[0, :]
    y = data_array[1, :]
    for idslope, slope in np.ndenumerate(freqs_mesh):
        phi = np.array([[offsets_mesh[idslope]], [slope]], dtype=float)
        loss_mesh[idslope] = compute_loss(x, y, model, phi)
    return offsets_vals, freqs_vals, loss_mesh


def make_loss_figure(offsets_vals, freqs_vals, loss_mesh, title="Loss Landscape", show_point=None):
    """Create loss landscape heatmap with contours. Optionally show a point (phi0, phi1)."""
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=loss_mesh,
            x=offsets_vals,
            y=freqs_vals,
            colorscale="Viridis",
            colorbar=dict(title="Loss"),
        )
    )
    fig.add_trace(
        go.Contour(
            z=loss_mesh,
            x=offsets_vals,
            y=freqs_vals,
            showscale=False,
            contours=dict(coloring="lines", showlabels=False),
            line=dict(color="rgba(128,128,128,0.5)", width=1),
            opacity=0.7,
        )
    )
    if show_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[show_point[0]],
                y=[show_point[1]],
                mode="markers",
                marker=dict(size=12, color="red", symbol="x"),
                name="Initial φ",
                showlegend=False,
            )
        )
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        height=600,
        xaxis_title="Offset φ0",
        yaxis_title="Frequency φ1",
        title=title,
    )
    return fig


def add_trajectory_trace(fig, phi_iters, name="trajectory", color="#00ff00", max_points=400):
    if phi_iters is None or phi_iters.size == 0:
        return fig
    n = phi_iters.shape[1]
    if n > max_points:
        # Subsample to keep UI responsive
        idx = np.linspace(0, n - 1, max_points).astype(int)
        pts = phi_iters[:, idx]
    else:
        pts = phi_iters
    fig.add_trace(
        go.Scatter(
            x=pts[0, :],
            y=pts[1, :],
            mode="lines+markers",
            name=name,
            marker=dict(size=5, color=color),
            line=dict(width=2, color=color),
            showlegend=False,
        )
    )
    return fig


def make_fit_figure(phi_final, title="Fitted Curve vs Data"):
    x_model = np.arange(-15, 15, 0.1)
    y_model = model(phi_final, x_model)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data[0, :],
            y=data[1, :],
            mode="markers",
            name="data",
            marker=dict(color="#1f77b4"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_model,
            y=y_model,
            mode="lines",
            name="model",
            line=dict(color="#e83e8c"),
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        height=400,
        title=title,
        xaxis_title="x",
        yaxis_title="y",
    )
    return fig


def compute_loss_series(phi_iters):
    x = data[0, :]
    y = data[1, :]
    losses = []
    for i in range(phi_iters.shape[1]):
        phi = phi_iters[:, i].reshape(2, 1)
        loss = compute_loss(x, y, model, phi)
        losses.append(float(loss))
    return np.array(losses)


def make_loss_iter_figure(losses, title="Loss vs Iteration"):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(losses))),
            y=losses,
            mode="lines",
            line=dict(color="#ff7f0e"),
            name="loss",
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        height=250,
        title=title,
        xaxis_title="iteration",
        yaxis_title="loss",
    )
    return fig


# Wrappers to normalize outputs to (phi_final, phi_iters)
def _random_search_wrap(data_array, initial_phi, n_searches, sigma):
    phi_iters, best_phi = random_search.random_search(
        data=data_array, n_searches=int(n_searches), initial_phi=initial_phi, sigma=float(sigma)
    )
    return best_phi, phi_iters


def _random_local_search_wrap(data_array, initial_phi, n_searches, step_size):
    phi_iters, best_phi = random_local_search.random_local_search(
        data=data_array, n_searches=int(n_searches), initial_phi=initial_phi, step_size=float(step_size)
    )
    return best_phi, phi_iters


# Optimizer registry in requested order
OPTIMIZERS = {
    "Random Search": {
        "func": lambda d, p, hp: _random_search_wrap(
            d, p, n_searches=int(hp["n_searches"]), sigma=float(hp["sigma"]) 
        ),
        "needs": ["n_searches", "sigma"],
    },
    "Random Local Search": {
        "func": lambda d, p, hp: _random_local_search_wrap(
            d, p, n_searches=int(hp["n_searches"]), step_size=float(hp["step_size"]) 
        ),
        "needs": ["n_searches", "step_size"],
    },
    "Gradient Descent": {
        "func": lambda d, p, hp: gradient_descent.gradient_descent(d, p, hp["learning_rate"], hp["n_epochs"]),
        "needs": ["learning_rate", "n_epochs"],
    },
    "Stochastic Gradient Descent": {
        "func": lambda d, p, hp: stochastic_gradient_descent.stochastic_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"]
        ),
        "needs": ["learning_rate", "n_epochs"],
    },
    "Mini-batch Gradient Descent": {
        "func": lambda d, p, hp: mini_batch_gradient_descent.mini_batch_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], batch_size=int(hp["batch_size"])
        ),
        "needs": ["learning_rate", "n_epochs", "batch_size"],
    },
    "Momentum Gradient Descent": {
        "func": lambda d, p, hp: momentum.momentum_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "beta"],
    },
    "Momentum Stochastic Gradient Descent": {
        "func": lambda d, p, hp: momentum.momentum_stochastic_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], batch_size=int(hp["batch_size"]), beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "batch_size", "beta"],
    },
    "Momentum Mini-batch Gradient Descent": {
        "func": lambda d, p, hp: momentum.momentum_mini_batch_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], batch_size=int(hp["batch_size"]), beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "batch_size", "beta"],
    },
    "Nesterov Gradient Descent": {
        "func": lambda d, p, hp: nesterov_momentum.nesterov_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "beta"],
    },
    "Nesterov Stochastic Gradient Descent": {
        "func": lambda d, p, hp: nesterov_momentum.nesterov_stochastic_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], batch_size=int(hp["batch_size"]), beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "batch_size", "beta"],
    },
    "Nesterov Mini-batch Gradient Descent": {
        "func": lambda d, p, hp: nesterov_momentum.nesterov_mini_batch_gradient_descent(
            d, p, hp["learning_rate"], hp["n_epochs"], batch_size=int(hp["batch_size"]), beta=hp["beta"]
        ),
        "needs": ["learning_rate", "n_epochs", "batch_size", "beta"],
    },
}


def run_optimizer(name, d, initial_phi, hyperparams):
    spec = OPTIMIZERS[name]
    return spec["func"](d, initial_phi, hyperparams)


# -------------------------------
# UI
# -------------------------------
st.set_page_config(page_title="Optimization Visualizer", layout="wide")
st.title("Optimization Algorithm Visualizer")
st.caption("Pick an initial point, choose an optimizer, and see its trajectory on the loss landscape and the fitted curve.")

# Compute and cache the loss grid once
with st.spinner("Computing loss landscape..."):
    OFFSETS, FREQS, LOSS_MESH = compute_loss_grid(data)

# Main controls
st.subheader("Run Mode")
mode = st.radio("Choose run mode", ["Select one", "Show all"], index=0, horizontal=True)
selected_optimizer = None
if mode == "Select one":
    selected_optimizer = st.selectbox("Choose an optimizer", list(OPTIMIZERS.keys()), index=0)

# Initial point picker (numeric inputs)
st.subheader("Choose Initial Point")
col_phi0, col_phi1, col_btn = st.columns([1, 1, 0.5])
phi0_input = col_phi0.number_input("Initial φ0 (offset)", value=2.7, step=0.1, format="%.3f", key="phi0_num")
phi1_input = col_phi1.number_input("Initial φ1 (frequency)", value=9.5, step=0.1, format="%.3f", key="phi1_num")
col_btn.write("")
col_btn.write("")  # Add spacing to align with input fields
update_point = col_btn.button("Update Point", key="update_initial_point")

# Use session state to store the confirmed initial point
if "phi0" not in st.session_state:
    st.session_state.phi0 = 2.7
    st.session_state.phi1 = 9.5

if update_point:
    st.session_state.phi0 = float(phi0_input)
    st.session_state.phi1 = float(phi1_input)

phi0 = st.session_state.phi0
phi1 = st.session_state.phi1
initial_phi = np.array([[phi0], [phi1]], dtype=float)

# Show loss landscape with the selected initial point
st.subheader("Loss Landscape with Initial Point")
fig_pick = make_loss_figure(OFFSETS, FREQS, LOSS_MESH, title="Loss landscape with initial φ", show_point=(phi0, phi1))
st.plotly_chart(fig_pick, use_container_width=True)

# Sidebar hyperparameters shown conditionally
needed_params = set()
if mode == "Show all":
    for spec in OPTIMIZERS.values():
        needed_params.update(spec["needs"])
elif mode == "Select one" and selected_optimizer is not None:
    needed_params.update(OPTIMIZERS[selected_optimizer]["needs"])

hyperparams = {}
if needed_params:
    st.sidebar.header("Parameters")
    seed = st.sidebar.number_input("Random seed", value=42, min_value=0, step=1)
    np.random.seed(int(seed))

    if "learning_rate" in needed_params:
        hyperparams["learning_rate"] = float(st.sidebar.number_input("learning_rate", value=0.3, step=0.1, format="%.4f"))
    if "n_epochs" in needed_params:
        hyperparams["n_epochs"] = int(st.sidebar.number_input("n_epochs", value=100, min_value=1, step=10))
    if "batch_size" in needed_params:
        hyperparams["batch_size"] = int(st.sidebar.number_input("batch_size", value=3, min_value=1, step=1))
    if "beta" in needed_params:
        hyperparams["beta"] = float(st.sidebar.number_input("beta (momentum)", value=0.6, min_value=0.0, max_value=0.9999, step=0.05, format="%.4f"))
    if "n_searches" in needed_params:
        hyperparams["n_searches"] = int(st.sidebar.number_input("n_searches (random)", value=100, min_value=1, step=10))
    if "sigma" in needed_params:
        hyperparams["sigma"] = float(st.sidebar.number_input("sigma (random search)", value=1.0, min_value=0.0, step=0.1, format="%.3f"))
    if "step_size" in needed_params:
        hyperparams["step_size"] = float(st.sidebar.number_input("step_size (random local)", value=0.3, min_value=0.0, step=0.05, format="%.3f"))

# Run button in main
run_clicked = st.button("Run", type="primary")

if run_clicked and needed_params:
    optimizers_to_run = list(OPTIMIZERS.keys()) if mode == "Show all" else [selected_optimizer]
    for opt_name in optimizers_to_run:
        if not opt_name:
            continue
        st.markdown("---")
        st.subheader(opt_name)
        try:
            phi_final, phi_iters = run_optimizer(opt_name, data, initial_phi, hyperparams)
        except Exception as e:
            st.error(f"Error running {opt_name}: {e}")
            continue

        col1, col2 = st.columns([1, 1])
        with col1:
            fig = make_loss_figure(OFFSETS, FREQS, LOSS_MESH, title=f"{opt_name}: Trajectory on Loss")
            fig = add_trajectory_trace(fig, phi_iters, name="trajectory")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fit_fig = make_fit_figure(phi_final, title=f"{opt_name}: Fitted Curve vs Data")
            st.plotly_chart(fit_fig, use_container_width=True)

        losses = compute_loss_series(phi_iters)
        loss_fig = make_loss_iter_figure(losses, title=f"{opt_name}: Loss vs Iteration")
        st.plotly_chart(loss_fig, use_container_width=True)
