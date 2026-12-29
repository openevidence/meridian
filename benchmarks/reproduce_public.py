#!/usr/bin/env python3
"""One-command public reproducibility benchmark for MERIDIAN vs UMAP, openTSNE, PaCMAP, and AnchorMap.

Downloads standard public datasets automatically (zero private data or local paths),
benchmarks every method at its default settings in an isolated subprocess on the same
machine (measuring cold fit, warm fit, peak RSS, exact 15-NN recall, global distance
Spearman correlation, 15-NN label purity, class fragmentation, and Swiss Roll intrinsic
geometry), prints a reproducible summary table, and saves a side-by-side 2D scatter plate.

Install dependencies:
    pip install meridian-embed umap-learn openTSNE pacmap anchormap scanpy scikit-learn matplotlib

Run (default ~2 min on 8 CPU cores; add --full for all 70,000 MNIST images):
    python reproduce_public.py --out-dir ./meridian_public_results
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Subprocess worker mode (runs one method on one dataset for clean Peak RSS)
# ---------------------------------------------------------------------------
def _peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns KiB
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def _worker_main(ds_path: str, method: str, out_npy: str, threads: int, seed: int) -> None:
    X = np.load(ds_path)["X"]

    def _fit_once() -> tuple[np.ndarray, dict]:
        if method == "MERIDIAN":
            from meridian import MERIDIAN
            model = MERIDIAN(seed=seed)
            Y = model.fit_transform(X)
            return Y, {"alpha_geo": float(getattr(model, "alpha_geo_", 0.0))}
        if method == "UMAP":
            import umap
            # Use default multi-threaded UMAP (passing random_state forces n_jobs=1 in umap-learn).
            model = umap.UMAP(n_jobs=threads)
            return model.fit_transform(X), {}
        if method == "openTSNE":
            from openTSNE import TSNE
            model = TSNE(n_jobs=threads, random_state=seed)
            return np.asarray(model.fit(X)), {}
        if method == "PaCMAP":
            import pacmap
            model = pacmap.PaCMAP()
            return model.fit_transform(X), {}
        if method == "AnchorMap":
            from anchormap import AnchorMap
            model = AnchorMap()
            return model.fit_transform(X), {}
        raise ValueError(f"Unknown method: {method}")

    t0 = time.perf_counter()
    _fit_once()
    cold_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    Y_warm, extra = _fit_once()
    warm_s = time.perf_counter() - t0

    np.save(out_npy, np.asarray(Y_warm, dtype=np.float32))
    print(json.dumps({
        "cold_s": cold_s,
        "warm_s": warm_s,
        "rss_mib": _peak_rss_mib(),
        "extra": extra,
    }))


# ---------------------------------------------------------------------------
# Dataset loaders (100% public, auto-downloaded and cached)
# ---------------------------------------------------------------------------
def load_public_datasets(cache_dir: Path, mnist_n: int, seed: int) -> dict[str, dict]:
    from sklearn.datasets import fetch_openml, make_swiss_roll
    from sklearn.decomposition import PCA

    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict] = {}

    # 1. PBMC 3k (real single-cell RNA-seq with 8 canonical cell types)
    pbmc_path = cache_dir / "pbmc3k_pca50.npz"
    if not pbmc_path.exists():
        import scanpy as sc
        sc.settings.datasetdir = str(cache_dir / "scanpy_data")
        adata = sc.datasets.pbmc3k_processed()
        X = np.ascontiguousarray(adata.obsm["X_pca"], dtype=np.float32)
        y = adata.obs["louvain"].cat.codes.to_numpy(dtype=np.int32)
        y_names = np.array([str(c) for c in adata.obs["louvain"].cat.categories.tolist()])
        np.savez_compressed(pbmc_path, X=X, y=y, y_names=y_names)
    d = np.load(pbmc_path, allow_pickle=True)
    datasets["PBMC 3k"] = {
        "path": str(pbmc_path),
        "X": d["X"],
        "y": d["y"],
        "y_names": d["y_names"].tolist(),
        "kind": "cat",
        "subtitle": f"PBMC 3k\n({len(d['X']):,} cells, 50 PCs)",
    }

    # 2. MNIST (PCA-50)
    mnist_path = cache_dir / f"mnist_{mnist_n}_pca50.npz"
    if not mnist_path.exists():
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=str(cache_dir / "openml"))
        X_raw = mnist.data.astype(np.float32) / 255.0
        y_all = mnist.target.astype(np.int32)
        if mnist_n < len(X_raw):
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(len(X_raw), size=mnist_n, replace=False))
            X_raw, y_all = X_raw[idx], y_all[idx]
        X_pca = PCA(n_components=50, random_state=seed).fit_transform(X_raw).astype(np.float32)
        np.savez_compressed(mnist_path, X=X_pca, y=y_all, y_names=np.array([str(i) for i in range(10)]))
    d = np.load(mnist_path, allow_pickle=True)
    datasets[f"MNIST {mnist_n // 1000}k"] = {
        "path": str(mnist_path),
        "X": d["X"],
        "y": d["y"],
        "y_names": d["y_names"].tolist(),
        "kind": "cat",
        "subtitle": f"MNIST {mnist_n // 1000}k\n({len(d['X']):,} digits, PCA-50)",
    }

    # 3. Swiss Roll (curved developable manifold)
    sr_path = cache_dir / "swiss_roll_10k.npz"
    if not sr_path.exists():
        X_sr, t_sr = make_swiss_roll(n_samples=10_000, noise=0.05, random_state=seed)
        np.savez_compressed(
            sr_path,
            X=X_sr.astype(np.float32),
            t=t_sr.astype(np.float32),
            h=X_sr[:, 1].astype(np.float32),
        )
    d = np.load(sr_path)
    datasets["Swiss Roll"] = {
        "path": str(sr_path),
        "X": d["X"],
        "t": d["t"],
        "h": d["h"],
        "kind": "cont_t",
        "subtitle": "Swiss Roll\n(10,000 pts, 3D sheet)",
    }

    # 4. 50D Isotropic Gaussian (structureless null control)
    g50_path = cache_dir / "gaussian_50d_10k.npz"
    if not g50_path.exists():
        rng = np.random.default_rng(seed)
        X_g = rng.standard_normal((10_000, 50)).astype(np.float32)
        r_g = np.linalg.norm(X_g, axis=1).astype(np.float32)
        np.savez_compressed(g50_path, X=X_g, r=r_g)
    d = np.load(g50_path)
    datasets["50D Gaussian (Null)"] = {
        "path": str(g50_path),
        "X": d["X"],
        "r": d["r"],
        "kind": "cont_r",
        "subtitle": "50D Isotropic Gaussian\n(10,000 pts, null control)",
    }

    return datasets


# ---------------------------------------------------------------------------
# Exact metrics
# ---------------------------------------------------------------------------
def precompute_ground_truth(ds: dict) -> dict:
    from sklearn.neighbors import NearestNeighbors

    X = ds["X"]
    N = len(X)
    rng = np.random.default_rng(2026)
    probe = np.arange(N) if N <= 5000 else np.sort(rng.choice(N, 5000, replace=False))
    nn_x = NearestNeighbors(n_neighbors=16, algorithm="brute", metric="euclidean", n_jobs=-1).fit(X)
    x_idx = nn_x.kneighbors(X[probe], return_distance=False)[:, 1:]
    ia = rng.integers(0, N, 100_000)
    ib = rng.integers(0, N, 100_000)
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    dx = np.linalg.norm(X[ia] - X[ib], axis=1)
    gt = {"probe": probe, "x_idx": x_idx, "ia": ia, "ib": ib, "dx": dx}
    if "t" in ds and "h" in ds:
        t = ds["t"].astype(np.float64)
        h = ds["h"].astype(np.float64)
        s = 0.5 * (t * np.sqrt(1.0 + t * t) + np.arcsinh(t))
        gt["d_intrinsic_2d"] = np.hypot(s[ia] - s[ib], h[ia] - h[ib])
    return gt


def mean_pieces_per_class(Y: np.ndarray, y: np.ndarray, min_frac: float = 0.02) -> float:
    N = len(Y)
    _, idx = cKDTree(Y).query(Y, k=16, workers=-1)
    idx = idx[:, 1:]
    counts_out = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        inv = np.full(N, -1, dtype=np.int32)
        inv[c_idx] = np.arange(len(c_idx), dtype=np.int32)
        src = np.repeat(np.arange(len(c_idx)), 15)
        dst = inv[idx[c_idx].ravel()]
        m = dst >= 0
        mat = coo_matrix((np.ones(m.sum()), (src[m], dst[m])), shape=(len(c_idx), len(c_idx)))
        _, cc = connected_components(mat + mat.T, directed=False)
        sizes = np.bincount(cc)
        counts_out.append(int((sizes >= min_frac * len(c_idx)).sum()))
    return float(np.mean(counts_out))


def score_embedding(Y: np.ndarray, ds: dict, gt: dict) -> dict:
    tree = cKDTree(Y)
    _, y_idx = tree.query(Y[gt["probe"]], k=16, workers=-1)
    y_idx = y_idx[:, 1:]
    r15 = float(np.mean([
        len(set(gt["x_idx"][i]).intersection(y_idx[i])) / 15.0
        for i in range(len(gt["probe"]))
    ]))
    dy = np.linalg.norm(Y[gt["ia"]] - Y[gt["ib"]], axis=1)
    sp_glob = float(spearmanr(gt["dx"], dy).statistic)
    out = {"r15": r15, "spearman_global": sp_glob}
    if "y" in ds:
        y = ds["y"]
        out["purity15"] = float(np.mean(y[y_idx] == y[gt["probe"], None]))
        out["pieces_per_class"] = mean_pieces_per_class(Y, y)
    if "d_intrinsic_2d" in gt:
        out["spearman_intrinsic_2d"] = float(spearmanr(gt["d_intrinsic_2d"], dy).statistic)
    return out


# ---------------------------------------------------------------------------
# Plotting (zero subsampling, shuffled draw order)
# ---------------------------------------------------------------------------
def save_comparison_plate(
    datasets: dict[str, dict],
    methods: list[str],
    coords: dict[tuple[str, str], np.ndarray],
    results: dict[str, dict],
    out_png: Path,
    threads: int,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
    ]
    n_rows, n_cols = len(datasets), len(methods)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols + 1.2, 4.3 * n_rows + 1.6), dpi=160, facecolor="white")
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]
    plt.subplots_adjust(left=0.09, right=0.985, top=0.905, bottom=0.035, wspace=0.08, hspace=0.20)

    fig.suptitle(
        "MERIDIAN vs Incumbents — Public Reproducibility Comparison (All Points, Shuffled Z-Order)",
        fontsize=15, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.935,
        f"Matched hardware ({threads} CPU threads) · Default library settings · Exact 15-NN recall (R15), global Spearman (Sp), warm time & peak RSS",
        ha="center", fontsize=10, color="#444444",
    )

    rng = np.random.default_rng(12345)
    for r_i, (ds_name, ds) in enumerate(datasets.items()):
        N = len(ds["X"])
        order = rng.permutation(N)
        pt_s = 3.5 if N < 5000 else (1.2 if N <= 15000 else 0.3)
        pt_a = 0.78 if N < 5000 else (0.55 if N <= 15000 else 0.42)
        if ds["kind"] == "cat":
            colors = np.array([palette[int(c) % len(palette)] for c in ds["y"]])[order]
        elif ds["kind"] == "cont_t":
            cvals = ds["t"][order]
        else:
            cvals = ds["r"][order]

        for c_i, meth in enumerate(methods):
            ax = axes[r_i, c_i]
            Y = coords.get((ds_name, meth))
            rec = results[ds_name].get(meth, {})
            if Y is None or rec.get("status") != "OK":
                ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes, color="red", fontweight="bold")
            else:
                Yp = Y[order]
                if ds["kind"] == "cat":
                    ax.scatter(Yp[:, 0], Yp[:, 1], c=colors, s=pt_s, alpha=pt_a, linewidths=0, rasterized=True)
                elif ds["kind"] == "cont_t":
                    ax.scatter(Yp[:, 0], Yp[:, 1], c=cvals, cmap="turbo", s=pt_s, alpha=pt_a, linewidths=0, rasterized=True)
                else:
                    ax.scatter(Yp[:, 0], Yp[:, 1], c=cvals, cmap="viridis", s=pt_s, alpha=pt_a, linewidths=0, rasterized=True)
                ax.set_aspect("equal", adjustable="datalim")
                if "spearman_intrinsic_2d" in rec:
                    s1 = f"R15={rec['r15']:.3f}  Int2D={rec['spearman_intrinsic_2d']:.3f}"
                elif "purity15" in rec:
                    s1 = f"R15={rec['r15']:.3f}  Sp={rec['spearman_global']:.3f}  P15={rec['purity15']:.3f}"
                else:
                    s1 = f"R15={rec['r15']:.3f}  Sp={rec['spearman_global']:.3f}"
                s2 = f"{rec['warm_s']:.2f}s · {rec['rss_mib']:.0f} MiB"
                ax.text(0.5, -0.03, f"{s1} | {s2}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=8.2, fontweight="bold" if meth == "MERIDIAN" else "normal")

            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1a56db" if meth == "MERIDIAN" else "#d0d0d0")
                sp.set_linewidth(1.6 if meth == "MERIDIAN" else 0.8)
            if r_i == 0:
                ax.set_title(meth, fontsize=12.5, fontweight="bold",
                             color="#1a56db" if meth == "MERIDIAN" else "#111111", pad=8)
            if c_i == 0:
                ax.set_ylabel(ds["subtitle"], fontsize=10.5, fontweight="bold", labelpad=8)

    fig.savefig(out_png, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Public reproducibility benchmark for MERIDIAN vs incumbents.")
    parser.add_argument("--out-dir", type=Path, default=Path("./meridian_public_results"))
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "meridian_public_bench")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mnist-n", type=int, default=10_000, help="MNIST subset size (default 10,000; use --full for 70,000)")
    parser.add_argument("--full", action="store_true", help="Run full 70,000 MNIST images")
    parser.add_argument("--_worker", nargs=5, metavar=("DS_PATH", "METHOD", "OUT_NPY", "THREADS", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        ds_path, method, out_npy, th, sd = args._worker
        _worker_main(ds_path, method, out_npy, int(th), int(sd))
        return

    mnist_n = 70_000 if args.full else args.mnist_n
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Detect available methods
    candidates = [
        ("MERIDIAN", "meridian"),
        ("UMAP", "umap"),
        ("openTSNE", "openTSNE"),
        ("PaCMAP", "pacmap"),
        ("AnchorMap", "anchormap"),
    ]
    methods, versions = [], {}
    for label, mod_name in candidates:
        try:
            mod = __import__(mod_name)
            methods.append(label)
            versions[label] = getattr(mod, "__version__", "unknown")
        except ImportError:
            print(f"[skip] {label} ({mod_name}) not installed", flush=True)
    if "MERIDIAN" not in methods:
        sys.exit("meridian-embed must be installed: pip install meridian-embed")

    print(f"Hardware: {platform.platform()} | threads={args.threads} | versions={versions}", flush=True)
    print("Loading public datasets...", flush=True)
    datasets = load_public_datasets(args.cache_dir, mnist_n=mnist_n, seed=args.seed)

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[var] = str(args.threads)

    results: dict[str, dict] = {}
    coords: dict[tuple[str, str], np.ndarray] = {}

    with tempfile.TemporaryDirectory() as td:
        for ds_name, ds in datasets.items():
            print(f"\n=== {ds_name} (N={len(ds['X']):,}, D={ds['X'].shape[1]}) ===", flush=True)
            gt = precompute_ground_truth(ds)
            results[ds_name] = {}

            for meth in methods:
                out_npy = os.path.join(td, f"{ds_name.replace(' ', '_')}_{meth}.npy")
                cmd = [
                    sys.executable, os.path.abspath(__file__),
                    "--_worker", ds["path"], meth, out_npy, str(args.threads), str(args.seed),
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip()[-300:]
                    print(f"  {meth:10s} | FAILED: {err}", flush=True)
                    results[ds_name][meth] = {"status": "FAIL", "error": err}
                    continue
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                Y = np.load(out_npy)
                coords[(ds_name, meth)] = Y
                scores = score_embedding(Y, ds, gt)
                rec = {"status": "OK", **info, **scores}
                results[ds_name][meth] = rec

                p15 = f"{rec['purity15']:.3f}" if "purity15" in rec else "  -  "
                pcs = f"{rec['pieces_per_class']:.2f}" if "pieces_per_class" in rec else "  - "
                extra = f"Int2D={rec['spearman_intrinsic_2d']:.3f}" if "spearman_intrinsic_2d" in rec else ""
                print(
                    f"  {meth:10s} | cold={rec['cold_s']:6.2f}s  warm={rec['warm_s']:6.2f}s  "
                    f"RSS={rec['rss_mib']:6.1f} MiB | R@15={rec['r15']:.3f}  Sp={rec['spearman_global']:.3f}  "
                    f"P@15={p15}  Pcs/Cls={pcs}  {extra}",
                    flush=True,
                )

    # Print clean summary Markdown table
    print("\n\n## Reproducible Benchmark Summary\n")
    print("| Dataset | Method | Cold (s) | Warm (s) | Peak RSS (MiB) | R@15 | Global Sp | P@15 | Pieces/Class | Swiss Int2D |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds_name in datasets:
        for meth in methods:
            r = results[ds_name].get(meth, {})
            if r.get("status") != "OK":
                print(f"| {ds_name} | {meth} | FAIL | - | - | - | - | - | - | - |")
                continue
            p15 = f"{r['purity15']:.3f}" if "purity15" in r else "—"
            pcs = f"{r['pieces_per_class']:.2f}" if "pieces_per_class" in r else "—"
            int2d = f"{r['spearman_intrinsic_2d']:.3f}" if "spearman_intrinsic_2d" in r else "—"
            print(
                f"| {ds_name} | {meth} | {r['cold_s']:.2f} | {r['warm_s']:.2f} | {r['rss_mib']:.1f} | "
                f"{r['r15']:.3f} | {r['spearman_global']:.3f} | {p15} | {pcs} | {int2d} |"
            )

    json_path = args.out_dir / "results.json"
    png_path = args.out_dir / "meridian_public_comparison.png"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"platform": platform.platform(), "threads": args.threads, "versions": versions, "results": results}, f, indent=2)
    save_comparison_plate(datasets, methods, coords, results, png_path, threads=args.threads)
    print(f"\nSaved metrics JSON -> {json_path}")
    print(f"Saved 2D comparison plate -> {png_path}")


if __name__ == "__main__":
    main()
