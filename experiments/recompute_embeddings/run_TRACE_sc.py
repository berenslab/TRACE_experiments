"""Recompute the TRACE embedding for the superior colliculus (SC) data.

How to run
==========

1. Make sure no other Python environment or TRACE copy interferes:

       deactivate          # only if another virtual environment is active, e.g. "(venv)" in the prompt
       unset PYTHONPATH    # otherwise another TRACE copy on PYTHONPATH may be imported

2. Set up the environment, from the repository root:

       git clone https://github.com/berenslab/TRACE_experiments.git
       cd TRACE_experiments
       uv sync

   This creates `.venv/` with the pinned package versions of the paper (Python 3.11, PyTorch 2.5.1 with
   CUDA 11.8, Lightning 2.4.0, tsimcne 0.4.13, NumPy 2.0.2) and the TRACE package (`trace-neuro`) at tag
   v0.9.0.

3. Check the environment:

       uv run python -c "import torch, lightning, tsimcne, trace_neuro; print(torch.__version__, torch.version.cuda, lightning.__version__, tsimcne.__version__, trace_neuro.__file__, torch.cuda.get_device_name(0))"

   Expected: `2.5.1+cu118 11.8 2.4.0 0.4.13 .../TRACE_experiments/.venv/.../trace_neuro/__init__.py <your GPU>`.
   `trace_neuro` must come from `.venv` of this repository.

4. Data:
       chirp_trials.h5     (chirp responses, ROIs x trials x time)
       bar_trials.h5       (moving bar responses)
       labels_bar.npy  (functional types OFF, ON-OFF, ON, Sbc; used only for colours)
   Default location: `data/superior_colliculus/` in this repository (see the README for the data download).

5. Run (training might take a while; on a remote machine start it inside `screen` or `tmux`):

       uv run python experiments/recompute_embeddings/run_TRACE_sc.py 2>&1 | tee run_$(date +%Y%m%d_%H%M).log

6. Output
    The embedding (.npy) and a plot (.png) are saved in experiments/recompute_embeddings/models/.
    Lightning also writes its logs to `lightning_logs/` in the current folder.

"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from trace_neuro import TRACE
from trace_neuro.data_loaders import load_data_sc

REPO_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_DIR / "data" / "superior_colliculus"
MODELS_DIR = Path(__file__).resolve().parent / "models"
SEED = 42

# Load data
data_chirp, data_bar, labels, type_names = load_data_sc(filepath=str(DATA_DIR))

# Train and embed (settings of Schmors et al. 2025)
model = TRACE(output_dim=2, n_epochs=1000, batch_size=1280, lr=0.1, n_trials_pp=[7, 5],
              device="cuda", random_state=SEED, num_workers=32)
Z = model.fit_transform([data_chirp, data_bar])

# Save embedding and labels
MODELS_DIR.mkdir(exist_ok=True)
name = f"sc_TRACE_seed{SEED}"
np.save(MODELS_DIR / f"{name}_embedding.npy", Z)
np.save(MODELS_DIR / f"{name}_labels.npy", labels)

# Plot embedding, coloured by response type (OFF, ON-OFF, ON, Sbc)
cmap = LinearSegmentedColormap.from_list("types", ["steelblue", "turquoise", "mediumseagreen", "black"], N=4)
order = np.random.default_rng(0).permutation(len(labels))  # random drawing order
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(Z[order, 0], Z[order, 1], c=labels[order], cmap=cmap, s=3, edgecolors="none", rasterized=True)
ax.axis("off")
fig.savefig(MODELS_DIR / f"{name}_embedding.png", dpi=300, bbox_inches="tight")
print(f"Saved embedding and plot in {MODELS_DIR}")
