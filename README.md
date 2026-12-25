# MERIDIAN (meridian-embed 0.21.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![CI](https://github.com/openevidence/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/openevidence/meridian/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**MERIDIAN** is a zero-tuning-knob manifold embedding library for tabular and single-cell data. It preserves local neighborhoods, unrolls curved manifolds without distorting flat clouds, projects new points with zero reference drift, and scales from hundreds of rows to 14M-cell atlases on GPU and CPU.

In **0.21.0**, **one unified every-row 2-D law runs on GPU and CPU at every size**, removing the CPU landmark fallback and long-group cuts. Large 8-core CPU atlases jump **1.3×–2.2× in Recall@15**, CPU NK gap links fall **24×–42×**, medium CPU fits run **1.7×–4.3× faster**, long-group cuts drop **9/30 → 0/30**, and 71-dataset mean GPU VRAM drops **18%**.

![MERIDIAN 0.21.0 unified one-law 8-core CPU maps across four large atlases](docs/meridian-one-law-cpu.png)

*Single-seed 8-core CPU maps (Euclidean default) across 1.26M immune, 585k lung, 1.3M mouse brain, and 1.5M 607-species atlases rendered in full 24-bit RGB directly from 0.20.0 vs. 0.21.0 fits (drawn Lung run 174 → 157 s, ~1.1× median across 5 runs). Immune NK links show >=2% piece tear (21.6% → 0.51%) alongside all-piece cuts (37.3% → 1.57%); faint interior grooves remain in mouse brain.*

![MERIDIAN 0.21.0 long-group integrity across 100k synthetic maps](docs/meridian-one-law-long-groups.png)

*Three of the 10 synthetic long-group shapes rendered directly from 0.20.0 vs. 0.21.0 fits (NVIDIA L4, seed 0): largest intact piece rises 51.9% → 100.0%, 64.5% → 99.9%, and 28.3% → 99.0% (plate uses every-second-cell check, within 0.4 pp of the 30-fit table). Across 10 shapes × 3 seeds (30 fits), cuts drop 9/30 (3 shapes) → 0/30 on both GPU and CPU.*

![MERIDIAN 0.20.0 exact CUDA list-search speedup across large atlases and wide features](docs/meridian-v020-transform-speed.png)

*Exact CUDA `transform()` list-search speedup (introduced in 0.20.0, preserved bit-for-bit in 0.21.0 with 0.0 max coordinate diff and 0/14,223,214 round-trip misses on NVIDIA L4).*

![MERIDIAN 0.19.0 every-row transform() neighbor recall across atlases and 91 open datasets](docs/meridian-new-cells.png)

*Every-row `transform()` neighbor recall (introduced in 0.19.0, preserved in 0.21.0; NVIDIA H100). On 91 open datasets in 0.21.0, `transform()` achieves 0.4912 Recall@15 and 0.9146 Trust@15 (+0.50 pp over 0.20.0).*

![MERIDIAN 0.18.0 full-row CUDA megascale comparison](docs/meridian-v018-real-maps.png)

*Full-row CUDA maps across 585k lung, 1.26M immune, 1.3M mouse brain, and 14.3M 607-species atlases (0.20.0 → 0.21.0 H100 Recall@15: 0.2719 → 0.2765 lung, 0.1229 → 0.1269 immune, 0.2117 → 0.2144 brain, 0.2648 → 0.2649 14.3M).*

## Highlights in 0.21.0

- **One unified every-row 2-D law on GPU and CPU:** Large CPU maps run the exact same every-row solver as GPU maps (1 seed each on 8 CPU cores). 1.26M Immune Recall@15 rises **0.0570 → 0.1276** (2.24×, Euclidean) and **0.0596 → 0.1303** (2.19×, cosine); 1.3M Brain rises **0.1274 → 0.2164** (1.70×); 585k Lung rises **0.2134 → 0.2807** (~1.1× faster across 5 runs, range 1.04×–1.37×); 1.5M 607-species rises **0.2714 → 0.3654**.
- **Long-group cuts eliminated & CPU NK tearing cut 24×–42×:** Across 10 shapes × 3 seeds (30 fits), cuts drop **9/30 (3 shapes) → 0/30** on GPU (min piece 0.2853 → **0.9901**) and CPU (0.3354 → **0.9904**). On 8-core CPU 1.26M Immune (Euclidean), NK links drop **21.61% → 0.51%** (`tear`, 42×) and **37.28% → 1.57%** (all pieces, 24×).
- **1.7×–4.3× faster medium CPU fits, lower GPU VRAM & bit-exact CPU threading:** 4-vCPU fits speed up **3.9×** (2k), **2.1×** median (**3.0×** mean, 12k), and **2.4×** (30k); 8-vCPU fits speed up **4.35×** (CNAE-9), **3.0×** (SwissRoll 15k), and **1.71×** (MNIST 70k); CPU fits are **0.0 bit-identical across 1, 4, and 8 Numba threads**.
  GPU VRAM drops **43%–72%** on digits/Mammoth/SwissRoll/50k–200k maps and **18%** on the 71-dataset suite (MNIST 70k L4 VRAM unchanged: 1,124 → 1,123 MiB).
- **Stronger global rank, cleaner nulls & Issue #20 M > 4,096 recall:** 71-dataset global rank improves **3.4128 → 3.2675** (overall **#1**, 3.579 ± 0.030 → 3.533 ± 0.052, within seed spread), CUDA repeatability reaches **1.000000** across 10/10 runs on 3 of 4 benchmark datasets (fourth 0.99955–0.99982), 50-D Gaussian `transform()` overlap drops **0.754 → 0.446**, and
  4-vCPU M > 4,096 frozen `partial_fit()` rises **0.1212 → 0.1370** (20k+5k) and **0.1078 → 0.1342** (20k+6k).
- **Backward compatibility & GPU fallback:** Saved `0.19`/`0.20` models continue to load, `transform()` with 0.0 drift, and run frozen/joint/capped `partial_fit()` cleanly. GPU machines without `cuda-bindings` now automatically fall back to the unified CPU solver (emitting a `RuntimeWarning`).

![MERIDIAN 0.18.0 continuous-group preservation across gaps](docs/meridian-v018-the-cut.png)

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)

## One-Law 8-Core CPU Atlases & Long-Group Benchmark (0.20.0 vs. 0.21.0)

| Benchmark (Atomic Paired, 1 Seed for CPU Atlases) | Recall@15 (0.20.0 → 0.21.0) | Trust@3k (0.20.0 → 0.21.0) | Global Sp (0.20.0 → 0.21.0) | Cuts / Integrity | Wall (s) | RSS / VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **585k Human Lung (8-vCPU, Euclidean, 1s)** | 0.2134 → **0.2807** | 0.9590 → **0.9705** | 0.6730 → **0.6733** | all-rows | 182.8 → **133.2** (~1.1× 5-run med) | 5.64 → **5.40 GiB** |
| **1.26M Human Immune (8-vCPU, Euclidean, 1s)** | 0.0570 → **0.1276** | 0.9463 → **0.9559** | 0.8942 → **0.9058** | NK 21.6%→**0.51%** (37.3%→**1.57%** all) | 267.3 → 375.4 | 6.37 → 7.72 GiB |
| **1.26M Human Immune (8-vCPU, cosine, 1s)** | 0.0596 → **0.1303** | 0.9575 → **0.9651** | 0.9381 → **0.9448** | all-rows | 249.1 → 281.3 | 6.46 → 7.36 GiB |
| **1.3M Mouse Brain (8-vCPU, Euclidean, 1s)** | 0.1274 → **0.2164** | 0.9512 → **0.9625** | 0.9093 → **0.9287** | all-rows | 260.7 → 357.1 | 6.01 → 7.96 GiB |
| **1.5M 607-Species (8-vCPU, Euclidean, 1s)** | 0.2714 → **0.3654** | 0.8704 → **0.9354** | 0.6439 → **0.6651** | all-rows | 189.4 → 343.4 | 6.03 → 8.18 GiB |
| **10 Long Shapes × 3 Seeds (L4 / CPU)** | — | — | — | **9/30 (3 shapes) → 0/30** (min 0.29→**0.99** GPU; 0.34→**0.99** CPU) | — | — |
| **Issue #20 Frozen `partial_fit` (4-vCPU, 5s)** | 20k+5k: 0.1212→**0.1370**; 20k+6k: 0.1078→**0.1342** | — | — | 5/5 seeds up | 1.89→3.37 / 2.03→3.14 | — |

## Direct-Path Benchmark: 0.20.0 vs. 0.21.0 (NVIDIA H100, 5 Interleaved Repeats)

| Dataset | Time 0.20.0 (s) | Time 0.21.0 (s) | VRAM 0.20.0 (MiB) | VRAM 0.21.0 (MiB) | Recall@15 0.20.0 | Recall@15 0.21.0 | Purity@15 0.20.0 | Purity@15 0.21.0 | Global Sp 0.20.0 | Global Sp 0.21.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fashion-MNIST 70K** | 1.000 | 0.880 ± 0.004 | 822.9 | 403.6 | 0.3988 | 0.3877 | 0.7857 | 0.7797 | 0.8862 | 0.8826 |
| **MNIST Digits 70K** | 1.017 | 1.009 ± 0.056 | 818.5 | 402.1 | 0.3853 | 0.3850 | 0.9527 | 0.9462 | 0.6522 | 0.6531 |
| **Heart 60K** | 0.975 | 0.870 ± 0.012 | 776.7 | 395.2 | 0.3441 | 0.3518 | 0.7256 | 0.7269 | 0.7988 | 0.7922 |
| **Immune 33K** | 1.012 | 0.798 ± 0.005 | 588.5 | 334.7 | 0.2836 | 0.3002 | 0.9403 | 0.9364 | 0.9515 | 0.9503 |
| **Hierarchical Tree 30K** | 0.782 | 0.606 ± 0.010 | 459.3 | 338.2 | 0.1661 | 0.2087 | 1.0000 | 1.0000 | 0.9774 | 0.9093 |
| **Hydra 22K** | 0.845 | 1.230 ± 0.004 | 403.6 | 259.8 | 0.4083 | 0.4143 | 0.8738 | 0.8725 | 0.9266 | 0.9383 |
| **Mammoth 10K** | 0.339 | 0.598 ± 0.026 | 230.8 | 114.2 | 0.8086 | 0.8066 | 0.9630 | 0.9632 | 0.9816 | 0.9824 |
| **Swiss Roll 15K** | 0.407 | 0.739 ± 0.007 | 367.5 | 207.8 | 0.8877 | 0.8845 | 0.9587 | 0.9586 | 0.3863 | 0.3892 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in 0.20.0 and 49/50 in 0.21.0 (0 false triggers on controls).

## Megascale Full-Row CUDA Atlases: 0.20.0 vs. 0.21.0 (NVIDIA H100)

| Atlas (Full-Row CUDA) | Recall@15 (0.20.0 → 0.21.0) | Trust / Purity | Global Sp (0.20.0 → 0.21.0) | Crowding / Cuts | Wall (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **585k Human Lung (2s)** | 0.2719 → **0.2765** | T15 0.9701 / P15 0.9633 | 0.6632 → **0.6706** | torn 5.23% → 5.82% | 3.71 → 3.70 | 1204 → 1293 |
| **1.26M Human Immune (2s)** | 0.1229 → **0.1269** | T15 0.9534 / P15 0.9762 | 0.9050 → **0.9079** | NK 0.28% → 1.04% (24s max 4.83%) | 10.75 → **8.24** | 2695 → 2686 |
| **1.3M Mouse Brain (5s)** | 0.2117 → **0.2144** | T15 0.9620 / C15 0.9507 | 0.9255 → **0.9297** | mx2k 113 → **99** | 8.05 → 8.62 | 2301 → 2329 |
| **14.27M 607-Species (3s)** | 0.2648 → **0.2649** | T3k 0.9143→0.9091 / C3k 0.8779 | 0.4731 → **0.4803** | rim 1 → 7 | 192.6 → 215.3 | 35009 → **34399** |

## Independent 21-Dataset Open Benchmark (0.20.0 vs. 0.21.0)

Five interleaved repeats on the frozen 21-dataset open harness (11 real + 10 curved, NVIDIA H100):

| Version (5 Repeats, H100) | Recall@15 | Trust@15 | Cont@15 | Global Sp | Unroll Sp (6) | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.20.0 | 0.6136 | 0.9799 | 0.9743 | 0.7924 | 0.9947 | 160.1 | 2301.1 |
| **MERIDIAN 0.21.0** | **0.6126** | **0.9813** | **0.9753** | **0.7944** | **0.9968** | 162.0 | 2340.5 |

All five null classes pass with **0 false unrolls**: depth nulls (0/4), row/column shuffle stability (Zeisel 5-shuffle Sp 0.9707, CPU/GPU Sp 0.9679), 5-seed unroll flip share (0/20 datasets), bidirectional role-swap reference drift (0.0 across Jurkat and all five atlases), and structureless controls up to 2M rows (0 false unrolls; Open-21 losses to openTSNE move 2 → 4).

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)

### Independent Blind Held-Out Evaluation (0.19.0 Completed; No New 0.21.0 Claim)

An independent blind benchmark on strictly unseen datasets evaluated **MERIDIAN 0.19.0** (not yet re-run on `0.20.0` or `0.21.0`):

- **Gen-3 Real blind OOS `transform()` sweep (20 unseen real cohorts incl. 8 >200k):** `0.19.0` won **20W / 0T / 0L** on query-to-reference Recall@15 (0.2976 → **0.3347**, +3.71 pp, 95% CI [+3.01, +4.31] pp) with **31.0% lower `transform()` VRAM** (542 → 374 MiB), 1.21× mean wall time (72.5 → 87.6 ms), and 0.0000 reference drift.
- **Gen-3 Real blind `fit()` parity on `0.19.0`:** Ranked #1 by mean on 5/9 metrics (3/9 strict #1 on `recall15`, `global_spearman`, `demap`; 5th first place on `kmeans_ari` within CI), with **13.3% lower mean `fit()` VRAM** across the 20 datasets (946 → 820 MiB on `N > 200k` cohorts), 7.1% faster megascale `fit()`, and **0/55 false unrolls** across all 20 real datasets and 35 null checks.
- **Gen-3 Real blind caveats on `0.19.0`:** On 50-D Gaussian bidirectional nulls, power-4 placement introduced coordinate collisions (`1,705–1,797` of 50k to 5dp), frozen `partial_fit()` dipped slightly on within-query `qry_recall15` (-0.52 pp), and one cohort dipped on `qry_centroid_spearman` (0.7947 → 0.7277, median flat 0.816 → 0.815).

## 71-Dataset Benchmark — 0.20.0 vs 0.21.0 (15 Methods, NVIDIA H100)

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.21.0 (s0)** | **3.5628 (#1)** | 3.8134 | 3.2288 | 0.4881 | 0.4782 | 0.4826 | 0.9614 | 0.9613 | 0.7638 | 0.7356 | 0.8578 | 0.3451 | 0.1329 | 0.54 / 0.59 |
| **MERIDIAN 0.21.0 (3-seed)** | **3.5332 ± 0.0516 (#1)** | 3.7324 | 3.2675 | 0.4884 | 0.4785 | 0.4830 | 0.9616 | 0.9613 | 0.7630 | 0.7350 | 0.8548 | 0.3506 | 0.1321 | 0.53 / 0.59 |
| MERIDIAN 0.20.0 (3-seed) | 3.5793 ± 0.0301 (#1) | 3.7042 | 3.4128 | 0.4859 | 0.4794 | 0.4811 | 0.9604 | 0.9622 | 0.7645 | 0.7380 | 0.8571 | 0.3445 | 0.1329 | 0.26 / 0.42 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | 0.3487 | 0.1280 | 0.281 / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

## Honest Trade-Offs and Limitations

- **Capped, frozen, & uncapped `partial_fit()`:** Capped joint `partial_fit()` slows **2.25×–7.76×** on CPU (worst 3.2 → 24.8 s) and **up to 3.1×** on GPU (0.28 → 0.86 s across 18 seeds; 1.11×–3.08×).
  Frozen updates without a cap slow up to **1.78×** median on CPU (20k+5k 1.89 → 3.37 s; first cold call 1.9 → 8.2 s) and **2.06×** on GPU (10k+2k 0.293 → 0.604 s).
  Uncapped joint updates adding novel stacked groups lower Global Spearman across all 4 stacked cases (0.831 → 0.690, 0.823 → 0.641, 0.730 → 0.676, 0.676 → 0.516).
  Adding a small batch to a large null cloud (47.5k+2.5k) raises center error up to 9.0× (0.048 → 0.437; 2.5k+47.5k 0.185 → 0.454, 2.5×), and short joint updates mix small novel groups slightly more (8/96 vs. 1/96).
- **Large CPU wall time & fit-only RSS vs. quality:** Running the unified every-row solver on 8 CPU cores takes longer on >1M atlases (Immune Euclidean 267 → 375 s, cosine 249 → 281 s, Brain 260.7 → 357.1 s [range 1.37×–1.82× slower across paired runs], 1.5M 189 → 343 s; Lung ~1.1× faster across 5 runs, range 1.04×–1.37×).
  Fit-only RSS changes -0.24 GiB on Lung (5.64 → 5.40 GiB), +1.35 GiB on Immune Euclidean (6.37 → 7.72 GiB), +0.90 GiB on Immune cosine (6.46 → 7.36 GiB), +1.95 GiB on Brain (6.01 → 7.96 GiB), and +2.15 GiB on 1.5M (6.03 → 8.18 GiB).
- **Small GPU latency & single-law trade-offs:** Small GPU fits (<15k rows) take ~0.12–0.33 s longer (digits 0.24 → 0.36 s while cutting VRAM 72%, 71-dataset median 0.26 → 0.53 s), and 14.27M T3k shifts 0.9143 → 0.9091.
  Max-radius disc KS drops 38%–59% at 200k/400k (+4% at 50k; 2M 30-D Gauss KS 0.0542 → 0.0554), while 20k CPU disc KS rises 2.5× (0.0099 → 0.0251) and 99.5th-percentile edge disc KS rises at 50k/200k/400k (0.0125 → 0.0322, 0.0188 → 0.0253, 0.0114 → 0.0223; 16–21% denser rim, 0 false unrolls).
  Curved rolls crack more: 6 Swiss rolls in 150k/300k (2→6 / 1→4 of 18) and narrow/wide 10-roll suite (10 → 8 of 10; 35 → 30 of 40 over 4 seeds, mean Spearman 0.900 → 0.897).
- **Additional single-law benchmark trade-offs:** CNAE-9 GSp 0.503 → 0.384, 10 nested spheres P15 0.952 → 0.776 (R15 rises 0.047 → 0.119), MNIST silhouette 0.195 → 0.150, Open-21 losses to openTSNE 2 → 4, and 24-seed H100 Immune NK tear shifts mean 1.00% → 1.46% / median 0.69% → 0.95% / max 3.26% → 4.83% (2-seed H100 0.28% → 1.04%).
- **Exact CUDA `transform()`, GPU fallback & diagnostics:** GPU machines without `cuda-bindings` fall back to the unified CPU solver with a warning. Cold post-`load()` NVRTC compile (`CUDA_CACHE_DISABLE=1`) takes 1.76–2.93 s on L4 (~0.75 s warm cache); large 2,000-D non-Euclidean batches remain slower than 0.19.0. Under degenerate query ties, `jacobian_norm` can spike; `map_radius2` shifts 3%–5% under axis rotation.
- **Open non-derived constants (`9`):** MERIDIAN has zero dataset-specific tuning knobs and retains **9** open non-derived statistical constants (plus the hardware-only CUDA list-search threshold and 4 secondary sweep-sensitive optimizer/move constants) audited in `docs/design-constants.md`.

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)

## Quick Start

```bash
# CPU (installs the unified every-row CPU solver; GPU machines without cuda-bindings also use CPU)
pip install meridian-embed

# Recommended on NVIDIA GPUs (enables native CUDA kernels & full speed/VRAM scaling)
pip install "meridian-embed[cuda]"
```

```python
from meridian import MERIDIAN

# Dense array, sparse CSR matrix (including N > atlas_size), or cosine/correlation/precomputed
model = MERIDIAN().fit(X)
Y = model.embedding_

# Zero-drift inductive projection + calibrated OOD novelty diagnostics
res = model.transform_with_diagnostics(X_new)
Y_new, novelty = res["Y"], res["novelty"]
model.partial_fit(X_more)
Y_all = model.embedding_

# Drop-in AnnData helper (zero hard scanpy/anndata dependency)
# from meridian import embed_anndata
# embed_anndata(adata, use_rep="X_pca")
```

## License

MIT — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
