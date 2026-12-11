# WiBOnet

![WiBOnet demo](assets/demo.gif)

Short demo: switch Pull Test, Thermal, and Sweep presets starting from a fast 1-wire view, replay smooth configurable step animations, toggle Stress (MPa) and Strain (%) heatmaps, edit custom material properties and Epoxy EMC aging, view Stress/Strain/Aging/Energy charts, and expand up to 4-side parallel IC layouts (12 wires) synced between 3D and 2D Top/Side panels

Live Demo: https://muhamadzahier.github.io/wire-bond-physic-WiBO/

A neural physics optimizer and 3D IC wirebonding visualizer. It solves 1 to 12 wirebonds in parallel (`[batch, 64, 3]`) under wire pull, thermal cycle, and epoxy sweep loads using `models/wibo_v1.0_85k.onnx` directly in the browser via ONNX Runtime Web (WASM) with no backend server required, or locally via FastAPI + ONNX Runtime with automatic PyTorch fallback.

The model is called `WiBONet`. It has `85,125` parameters (`388.2 KB` ONNX) and runs directly in the browser via ONNX Runtime Web, on CPU through FastAPI + ONNX Runtime, or standalone via `scripts/predict.py`, or falls back automatically to rod-preconditioned gradient descent if model weights are missing.

## What This Solves

Wirebond reliability depends on stress peaks in the Heat-Affected Zone (HAZ) right above the ball bond and at the wedge bond heel across multi-pin IC packages, as well as multi-year thermal cycling under epoxy mold compound (EMC) encapsulation. Running full finite element analysis for every loop height, span, pitch, wire diameter, material spec, or aging scenario is slow. WiBOnet runs batched 3D optimization steps directly from exact closed-form rod physics forces using the `WiBONet` ONNX graph network and guards every wire with a per-wire Energy Safety Gate line search so potential energy never jumps up.

## Architecture

Instead of predicting deformed wire coordinates in one shot, `WiBONet` takes the current 64-node geometry, exact rod physics forces, previous force, step history, local HAZ stiffness, and pinned flags across all `B` parallel wires, then predicts small 3D steps iteratively (`10` default fast interactive steps, configurable `5` to `40` steps for Play replay).

- Fast 1-wire default view with instant local 3D/2D preview (`0 ms` lag while dragging) and a top progress bar (`Loading stress` / `Loading play`) while ONNX finishes in the background
- Expandable 4-side IC configuration (`N/E/S/W` sides, per-side wire counts and pitch, die width/length/height, and per-wire overrides) for `1` to `12` parallel wires
- 64-node cubic Bezier arc-length resampled wire centerline with pinned ball bond (nodes `0, 1`) and pinned wedge bond (nodes `62, 63`) seated cleanly on silver pads
- Heat-Affected Zone (HAZ) stiffness reduction applied to nodes `2` to `8`
- Multi-hop graph edges at offsets `+/-1`, `+/-4`, and `+/-16` so tension and bending info crosses all 64 nodes in 3 message-passing layers
- 12 node input features (`f_t`, `f_prev`, `dx_prev`, `stiffness_scale`, `is_pinned`, `s_coord`) and 4 edge features (3D relative offset and distance)
- Pure-NumPy + O(N) Thomas tridiagonal preconditioning (`G_bend` and `G_ax`) + `ONNX Runtime` inference (`wibo_v1.0_85k.onnx`) + backtracking line search (`max_line_search_halvings = 4`)
- Custom editable wire material parameters (`Au`, `Cu`, `Al`, or custom Young's modulus, yield/fracture strength, CTE) plus Epoxy EMC stiffness/CTE and Coffin-Manson multi-year strain and life estimation
- Clean shadowless and textureless black-and-white studio UI with 3 separated islands (`Controls`, `Values & Charts`, and `IC View & 2D Box`)

| Item | Value |
| :--- | :--- |
| Model name | `WiBO v1.0 (85K)` |
| Primary runtime | `ONNX Runtime` (`models/wibo_v1.0_85k.onnx`) |
| Fallback weights | `models/wibo_model.pt` or built-in PyTorch GD |
| Parameters | `85,125` |
| ONNX model size | `388.2 KB` |
| PyTorch weights size | `392.9 KB` |
| Nodes per wire | `64` |
| Parallel batch size | `1` to `12` wires (4 IC sides `N/E/S/W`) |
| Node features | `12` |
| Edge features | `4` |
| Hidden dimension | `64` |
| Message-passing layers | `3` |
| Hop offsets | `1, 4, 16` |
| Interactive / Play steps | `10` fast solve / `5` to `40` Play steps |
| Materials | `Gold (Au)`, `Copper (Cu)`, `Aluminum (Al)`, `Custom` |

## Training

The notebook trains `WiBONet` self-supervised for `300` steps with no FEA labels, minimizing normalized potential energy and residual force across random batches of `32` wirebond geometries and random pull, thermal, and sweep loads (`unroll_steps = 12`, `tbptt_chunk = 4`, `AdamW`, `lr = 1e-3`).

![Training loss and average energy drop](assets/training_curves.png)

## Results

All numbers below come directly from the Colab validation run in `wibo_wirebonding.ipynb` comparing 25-step `WiBONet` against 600-iteration `LBFGS` on 10 unseen test wires on Tesla T4.

| Wire | Mode | E_LBFGS | E_WiBO | E_Err | StrainErr% | WiBO_ms | LBFGS_ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | pull | -1.9822 | -1.9172 | 0.0650 | 1.1412% | 307.31 | 5850.41 |
| 2 | pull | -9.3970 | -8.9752 | 0.4217 | 0.9125% | 285.76 | 6980.07 |
| 3 | pull | -0.5449 | -0.5978 | 0.0529 | 0.0879% | 334.65 | 6135.83 |
| 4 | pull | -3.2587 | -3.1866 | 0.0722 | 0.8700% | 275.57 | 5983.75 |
| 5 | thermal | 0.0025 | 0.0065 | 0.0040 | 0.2311% | 330.78 | 8463.33 |
| 6 | thermal | 0.1487 | 0.1674 | 0.0188 | 0.2551% | 302.81 | 6728.61 |
| 7 | thermal | 0.0425 | 0.1386 | 0.0961 | 0.2486% | 331.17 | 6647.87 |
| 8 | sweep | -0.4697 | -0.4366 | 0.0331 | 0.1438% | 282.64 | 5686.13 |
| 9 | sweep | -1.7747 | -1.6736 | 0.1010 | 0.0269% | 301.35 | 6921.75 |
| 10 | sweep | -1.4014 | -1.2775 | 0.1239 | 0.2851% | 305.80 | 5781.43 |
| Mean | all | | | 0.0989 | 0.4202% | 305.78 | 6517.92 |

`WiBONet` achieves `0.0989` mean energy error and `0.4202%` mean max strain error while running `21.32x` faster than LBFGS (`305.78 ms` vs `6517.92 ms`).

![3D pull strain and energy convergence](assets/strain_convergence.png)

## Limitations

- Stress is computed linearly from equivalent axial plus bending strain (`total_strain * E_mpa`) without elastoplastic yield hardening
- Wire geometry uses a 64-node 1D centerline rod model without full 3D solid contact or neck fillet meshing
- Epoxy sweep and EMC aging loads use decoupled elastic foundation and Coffin-Manson fatigue estimation rather than coupled fluid-structure or viscoplastic FEM

## Model Files

Place ONNX / PyTorch weights and config in the root `/models` folder:

- `models/wibo_v1.0_85k.onnx` (loaded first via ONNX Runtime)
- `models/wibo_model.pt` (PyTorch fallback if ONNX file is absent)
- `models/wibo_config.json`

If no model file is present, `backend/model.py` switches automatically to `fallback` mode using batched PyTorch rod-preconditioned gradient descent with the same Energy Safety Gate line search.

## Setup and Run

### 1. Backend (FastAPI + ONNX Runtime)

Windows:

```text
cd backend
python -m venv ..\.venv
..\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

macOS or Linux:

```text
cd backend
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Health check: `GET http://127.0.0.1:8000/api/health`

### 2. Frontend (Vite + React Three Fiber)

In a second terminal:

```text
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. Vite proxies `/api` requests to `http://127.0.0.1:8000`.

### 3. Standalone CLI Inference (`scripts/predict.py`)

Run batched ONNX inference directly without starting the web server:

```text
python scripts/predict.py --wires 5 --pitch 0.24 --mode pull --material Gold --load 24
```

## Repository Files

| File | Purpose |
| :--- | :--- |
| `README.md` | Project overview, architecture, benchmark results, and setup |
| `LICENSE` | MIT License |
| `index.html` | GitHub Pages static web app entrypoint running `WiBONet` via ONNX Runtime Web |
| `web/` | Built static frontend assets served by GitHub Pages |
| `.nojekyll` | Disables Jekyll processing on GitHub Pages |
| `backend/physics.py` | Batched 64-node Bezier loop generator, closed-form forces, strain, stress, and aging |
| `backend/model.py` | ONNX Runtime wrapper, O(N) Thomas solver, `WiBONet`, and PyTorch fallback |
| `backend/main.py` | FastAPI server (`/api/health` and `/api/simulate`) with request cancellation |
| `backend/requirements.txt` | Python dependencies (`onnxruntime`, `torch`, `fastapi`) |
| `scripts/predict.py` | Standalone CLI runner using `models/wibo_v1.0_85k.onnx` |
| `frontend/src/App.jsx` | Auto runtime selector (FastAPI or ONNX Web), instant preview, progress bar, and export |
| `frontend/src/utils/browserSolver.js` | Client-side ONNX Runtime Web (WASM) + O(N) Thomas rod physics solver |
| `frontend/src/components/WireScene.jsx` | Fast shadowless 3D IC package, wire heatmap, sculpted wedge/ball bonds, and 3D handles |
| `frontend/src/components/ICConfigIsland.jsx` | Lower-right island with linked `2D Top`, `2D Side`, and `IC Size` 4-side controls |
| `frontend/src/components/ControlPanel.jsx` | Left island with presets, load, custom material, Epoxy EMC aging, and configurable Play |
| `frontend/src/components/MetricsPanel.jsx` | Top-right island with timing, wire switcher, metrics, life %, and Recharts plots |
| `frontend/src/components/ColorLegend.jsx` | Bottom-center loading progress bar, Stress/Strain toggle, reset view, and scale bar |
| `models/wibo_v1.0_85k.onnx` | Trained `WiBONet` ONNX model (`85,125` params, `388.2 KB`) |
| `models/wibo_model.pt` | Trained `WiBONet` PyTorch weights (`392.9 KB`) |
| `models/wibo_config.json` | Model architecture and physics configuration |
| `wibo_wirebonding.ipynb` | Colab training, LBFGS benchmark, and ONNX export notebook |
| `assets/demo.gif` | Live 3D wirebond, Play animation, custom material, aging, and 4-side IC demo GIF |
| `assets/training_curves.png` | Self-supervised physics training curves |
| `assets/strain_convergence.png` | 3D pull strain and convergence plot from notebook |
