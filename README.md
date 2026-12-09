# TRACE_experiments
Repository to reproduce figures from `TRACE: Contrastive learning for multi-trial time-series data in neuroscience` by `Schmors et al., 2025`.

To run the `TRACE` algorithm on your own data refer to the package repository [TRACE](https://github.com/berenslab/TRACE).

# Setting the environment up

The environment is managed with [uv](https://docs.astral.sh/uv/). It pins the exact package versions
used for the paper (Python 3.11, PyTorch 2.5.1 with CUDA 11.8, Lightning 2.4.0, tsimcne 0.4.13,
NumPy 2.0.2) and the TRACE package (`trace-neuro`) at tag [`v0.9.0`](https://github.com/berenslab/TRACE/tree/v0.9.0).

```bash
git clone https://github.com/berenslab/TRACE_experiments.git
cd TRACE_experiments
uv sync
```

# Data
To reproduce figures please download the data directory from [zenodo](https://zenodo.org/records/17425744) and copy its contents to `./data`. 

# Reproducibility

- The embeddings in the paper were computed on an NVIDIA A40 GPU. 
- If you want to recompute embeddings (instead of loading them from `./data`) run TRACE in this environment, with `random_state=42`, and `num_workers=32`.
- On other GPUs the results will differ slightly because GPU floating-point operations differ between GPUs.
- PyTorch 2.5.1 with CUDA 11.8 does not run on the newest GPU generations (e.g. NVIDIA RTX 50xx, B200).


# Contributions
* Lisa Schmors
* Dominic Gonschorek
