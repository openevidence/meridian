# MERIDIAN

[![PyPI](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![CI](https://github.com/openevidence/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/openevidence/meridian/actions/workflows/ci.yml)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**MERIDIAN** (`meridian-embed`) is a manifold embedding library for single-cell and tabular data with zero dataset-specific tuning knobs. It preserves local neighborhoods and global geometry in the same layout, unrolls curved manifolds without distorting flat clouds, and supports zero-drift out-of-sample projection and streaming updates from small tables up to multi-million-cell atlases.

![Four panels comparing MERIDIAN with other embedding methods. A: highest mean local neighbor recall (0.36) and global distance correlation (0.87) of eight methods. B: least CPU memory (420 MiB) and second-fastest fit (18.8 s) of seven. C: 4.7 to 5.5 times less total memory on a GPU. D: fastest, least memory and highest recall on 1.3M cells.](docs/meridian-benchmarks.png)

*Twenty unseen real datasets on matched hardware and a 1.3M-cell mouse brain atlas (measured on MERIDIAN 0.27; see CHANGELOG.md for subsequent layout updates). In panel A, MERIDIAN leads the runner-up by 0.04 neighbor recall (95% CI 0.03–0.05) and 0.03 distance Spearman (0.02–0.04). In panel B, UMAP was run deterministically (`random_state` fixed, which single-threads `umap-learn`); with `n_jobs=8` and `random_state=None`, warm multi-threaded UMAP 0.6.1 runs near parity with MERIDIAN on warm CPU wall time, while MERIDIAN still leads on cold start (no JIT delay), 2.2–5.1× lower peak RAM, multi-thread determinism, and local+global recall. Panel D compares default `cuML UMAP` and `AnchorMap GPU` on one H100; TorchDR UMAP (79 s, 8.4 GiB) is omitted from panel C. Run [`benchmarks/reproduce_public.py`](benchmarks/reproduce_public.py) to benchmark MERIDIAN against UMAP, openTSNE, PaCMAP, and AnchorMap on public datasets on your own machine.*

## Install

```bash
# CPU (NumPy, SciPy, Numba; compiled Linux x86-64 and Apple Silicon arm64 kernels bundled)
pip install meridian-embed

# NVIDIA Ampere or newer on Linux (adds cuFFT; no PyTorch or runtime compiler required)
pip install "meridian-embed[cuda]"
```

## Quick Start

```python
from meridian import MERIDIAN

# Fit dense arrays, sparse CSR matrices, AnnData objects, or local/HTTP .pbx files
model = MERIDIAN().fit(X)
coords = model.embedding_

# Project new observations without moving the reference map, with calibrated novelty scores
result = model.transform_with_diagnostics(X_new)
new_coords, novelty = result["Y"], result["novelty"]

# Stream additional batches into an existing embedding
model.partial_fit(X_more)
all_coords = model.embedding_
```

For Scanpy and AnnData workflows, pass a PCA or low-dimensional representation (`use_rep="X_pca"`):

```python
from meridian import embed_anndata

embed_anndata(adata, use_rep="X_pca")  # also accepts obsp['connectivities'] or X_ventris/X_scVI
```

Or run directly from the command line:

```bash
meridian embed sample.h5ad --use-rep X_pca --n-jobs 8 -o out.h5ad
```

## Why MERIDIAN

- **Local and global structure together:** Leads UMAP, openTSNE, PaCMAP, TriMap, PHATE, and AnchorMap on both local neighbor preservation and global distance order across unseen real datasets, with zero dataset-specific hyperparameter tuning.
- **Curved manifolds without false unrolling:** Detects genuine intrinsic curvature (such as rolled sheets) and lays them flat while leaving flat or Gaussian clouds intact across structureless null controls.
- **Zero-drift out-of-sample projection and novelty scoring:** Maps unseen cells onto a frozen reference without moving reference points, and calibrates out-of-distribution novelty strictly from local neighborhood isolation so diffuse or rare subpopulations are not falsely flagged.
- **Low memory and fast cold starts on CPU and GPU:** Uses no PyTorch. Compiled Linux CPU kernels are deterministic across thread counts and use the lowest peak memory of any nonlinear method tested (2.2–5.1× below UMAP), while native GPU kernels use 4.7–5.5× less total memory (host RAM plus GPU VRAM) than cuML UMAP or AnchorMap GPU and embed 1.3M cells directly in under five seconds on one H100.
- **Direct biological data support:** Accepts NumPy arrays, sparse CSR matrices, `AnnData` objects, and zero-dependency `.pbx` files (local or over HTTP/HTTPS) directly across `fit()`, `transform()`, `partial_fit()`, and `embed_anndata()`.

## How It Works

MERIDIAN builds a scale-invariant neighborhood graph from the input data, tests whether local neighborhoods lie on an intrinsically curved surface before choosing geodesic versus ambient distances, and lays out every observation directly under a balanced two-dimensional Cauchy field coupled to multi-scale rank order, keeping large cluster interiors smooth and evenly filled without foam or pinching. New observations are placed through regularized local tangent charts anchored on their nearest reference neighbors, keeping the reference embedding untouched while preserving order even for far out-of-distribution inputs, with optional split-conformal novelty p-values and Benjamini–Hochberg FDR control via `calibrate_novelty()` and `novelty_pvalues()`.

## Limitations and Trade-Offs

- **Sparse high-dimensional inputs:** Euclidean and cosine fits on sparse CSR matrices use a native sparse k-NN kernel with zero dense `(N, D)` allocation; correlation fits densify row-centered slices, and for very large single-cell atlases passing a reduced representation such as PCA (`use_rep="X_pca"`, typically 30–100 dimensions) remains fastest.
- **Multi-modal class layouts:** Because MERIDIAN prioritizes faithful global distance order alongside local neighborhoods, datasets with distinct within-class sub-modes (such as handwritten digit styles in MNIST) can separate into multiple sub-clusters rather than collapsing each class into one isolated island.
- **Warm repeat speed on small datasets:** On 8-thread CPUs, AnchorMap fits slightly faster on average (at 2.3× more memory) and multi-threaded UMAP (`random_state=None`) runs near parity on warm fits; on repeat small-dataset GPU fits, cuML UMAP is faster on average (at 4.8× more total memory). MERIDIAN leads on cold-start speed, peak memory, and million-cell GPU atlases.
- **Fixed design constants:** MERIDIAN has zero dataset-specific tuning knobs and documents its six fixed internal design constants openly in [`docs/design-constants.md`](docs/design-constants.md).

## Documentation and History

- **Public reproducibility script:** [`benchmarks/reproduce_public.py`](benchmarks/reproduce_public.py)
- **Release history:** [`CHANGELOG.md`](CHANGELOG.md)
- **Design constants audit:** [`docs/design-constants.md`](docs/design-constants.md)
- **Citation:** [`CITATION.cff`](CITATION.cff)

## Citation

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {MERIDIAN: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  url     = {https://github.com/openevidence/meridian},
  note    = {Corresponding author: OpenEvidence}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

## License

MIT — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
