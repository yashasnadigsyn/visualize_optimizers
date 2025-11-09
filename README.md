 # Visualize Optimization Algorithms

 A small project to visualize optimization algorithms on a 2-parameter Gabor model using a Streamlit UI.

 ## Features
 - Loss landscape heatmap + contours.
 - Click to pick the initial point (φ0, φ1) with numeric fallback.
 - Run any optimizer or "Show all" to compare.
 - For each optimizer:
   - Trajectory overlay on the loss landscape.
   - Fitted curve vs. data.
   - Loss vs. iteration chart.

 ## Quickstart

 ### 1) Install dependencies (uv)
 This project uses uv for dependency management. If you don't have uv:
 - Install: https://docs.astral.sh/uv/getting-started/installation/

 Then, from the project root:
 ```bash
 uv sync
 ```

 ### 2) Run the Streamlit app
 ```bash
 uv run streamlit run app.py
 ```
 The app will start on http://localhost:8501.

 ## Notes
 - The dataset is in `data/gabor_data.py`.
 - The model and loss are in `models/gabor_model.py`.
 - Optimizers live in `optimizers/` and are wired into the UI via a small registry.
 - The loss grid is cached to keep the app responsive.

 ## Project Structure
 ```
 .
 ├── app.py                      # Streamlit UI
 ├── data/
 │   └── gabor_data.py           # data array
 ├── models/
 │   └── gabor_model.py          # model, loss, gradient
 ├── optimizers/                 # optimizers implementations
 ├── utils/
 │   └── plotting.py             # matplotlib plotting (not used by app.py)
 ├── pyproject.toml              # deps
 └── uv.lock                     # lockfile
 ```

