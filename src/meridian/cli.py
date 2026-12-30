"""Command-line interface for MERIDIAN (`meridian embed`, `meridian transform`)."""
from __future__ import annotations

import argparse
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

_SUPPORTED_OUT_EXTS = (".h5ad", ".npy", ".npz", ".csv", ".tsv")


def _validate_output_path(out_path: str) -> str:
    lower = Path(out_path).name.lower()
    for ext in _SUPPORTED_OUT_EXTS:
        if lower.endswith(ext):
            return ext
    raise ValueError(
        f"Unsupported output format for {out_path!r}. Expected one of: {', '.join(_SUPPORTED_OUT_EXTS)}."
    )


def _load_input(path: str, npz_key: str | None = None):
    """Load an input matrix or AnnData/PBX source from disk (or HTTP(S) .pbx URL)."""
    from ._pbx import is_pbx_source

    if is_pbx_source(path):
        return "pbx", path
    lower = path.lower()
    if lower.endswith(".h5ad"):
        try:
            import anndata
        except ImportError as exc:
            raise RuntimeError("Reading .h5ad files requires the optional `anndata` package (`pip install anndata`).") from exc
        return "h5ad", anndata.read_h5ad(path)
    if lower.endswith(".npy"):
        try:
            arr = np.load(path, allow_pickle=False)
        except ValueError as exc:
            raise ValueError(f"Failed to read .npy file {path!r}: invalid or pickled array data ({exc}).") from exc
        return "array", arr
    if lower.endswith(".npz"):
        data = np.load(path, allow_pickle=False)
        key = npz_key or (data.files[0] if data.files else None)
        if key is None or key not in data:
            raise ValueError(f"Key {npz_key!r} not found in {path!r} (available: {list(data.files)}).")
        return "array", data[key]
    if lower.endswith(".tsv"):
        return "array", np.loadtxt(path, delimiter="\t", dtype=np.float32)
    if lower.endswith(".csv"):
        return "array", np.loadtxt(path, delimiter=",", dtype=np.float32)
    raise ValueError(f"Unsupported input format for {path!r}. Expected .h5ad, .pbx, .npy, .npz, .csv, or .tsv.")


def _save_output(
    out_path: str,
    coords: np.ndarray,
    *,
    key_added: str = "X_meridian",
    adata: Any = None,
    extra: dict[str, np.ndarray] | None = None,
) -> None:
    """Save embedding coordinates (or mutated AnnData) to disk."""
    ext = _validate_output_path(out_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".h5ad":
        if adata is None:
            try:
                import anndata
            except ImportError as exc:
                raise RuntimeError("Writing .h5ad files requires the optional `anndata` package.") from exc
            adata = anndata.AnnData(X=np.empty((coords.shape[0], 0), dtype=np.float32))
            adata.obsm[key_added] = np.asarray(coords, dtype=np.float32)
            if extra:
                for dk, dv in extra.items():
                    adata.obs[dk] = np.asarray(dv, dtype=np.float32)
        adata.write_h5ad(out)
        return
    if ext == ".npy":
        np.save(out, np.asarray(coords, dtype=np.float32))
        return
    if ext == ".npz":
        payload = {key_added: np.asarray(coords, dtype=np.float32)}
        if extra:
            payload.update(extra)
        np.savez(out, **payload)
        return
    if ext == ".tsv":
        np.savetxt(out, np.asarray(coords, dtype=np.float32), delimiter="\t")
        return
    if ext == ".csv":
        np.savetxt(out, np.asarray(coords, dtype=np.float32), delimiter=",")
        return


def _cmd_embed(args: argparse.Namespace) -> int:
    from .anndata import embed_anndata
    from .meridian import MERIDIAN

    out_ext = _validate_output_path(args.output)
    kind, obj = _load_input(args.input, npz_key=args.npz_key)
    if kind == "array" and args.use_rep is not None:
        raise ValueError("--use-rep is only valid with .h5ad or .pbx inputs.")
    if kind == "array" and args.neighbors_key is not None:
        raise ValueError("--neighbors-key is only valid with .h5ad inputs.")

    fit_kwargs: dict[str, Any] = {
        "n_components": args.n_components,
        "n_neighbors": args.n_neighbors,
        "n_epochs": args.n_epochs,
        "device": args.device,
        "seed": args.seed,
        "n_jobs": args.n_jobs,
    }
    adata_out = None
    if kind == "h5ad" or (kind == "pbx" and (out_ext == ".h5ad" or args.use_rep is not None)):
        adata_out, model = embed_anndata(
            obj,
            use_rep=args.use_rep,
            neighbors_key=args.neighbors_key,
            key_added=args.key_added,
            metric=args.metric,
            return_model=True,
            **fit_kwargs,
        )
        coords = adata_out.obsm[args.key_added]
    else:
        if args.neighbors_key is not None:
            raise ValueError("--neighbors-key is only valid with .h5ad inputs.")
        model = MERIDIAN(metric=args.metric or "euclidean", **fit_kwargs)
        coords = model.fit_transform(obj)

    if args.save_model:
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save_model)

    _save_output(args.output, coords, key_added=args.key_added, adata=adata_out)
    return 0


def _cmd_transform(args: argparse.Namespace) -> int:
    from .anndata import embed_anndata
    from .meridian import MERIDIAN

    out_ext = _validate_output_path(args.output)
    if args.diagnostics_prefix and out_ext not in (".h5ad", ".npz"):
        raise ValueError("--diagnostics-prefix requires an .h5ad or .npz output path.")

    model = MERIDIAN.load(args.load_model)
    if args.n_jobs is not None:
        model.set_params(n_jobs=args.n_jobs)
    if args.device is not None:
        model.set_params(device=args.device)

    kind, obj = _load_input(args.input, npz_key=args.npz_key)
    if kind == "array" and args.use_rep is not None:
        raise ValueError("--use-rep is only valid with .h5ad or .pbx inputs.")

    adata_out = None
    extra: dict[str, np.ndarray] = {}
    if kind == "h5ad" or (kind == "pbx" and (out_ext == ".h5ad" or args.use_rep is not None)):
        adata_out = embed_anndata(
            obj,
            use_rep=args.use_rep,
            key_added=args.key_added,
            model=model,
            diagnostics_prefix=args.diagnostics_prefix,
            copy=True,
        )
        coords = adata_out.obsm[args.key_added]
        if args.diagnostics_prefix and out_ext == ".npz" and hasattr(adata_out, "obs"):
            for dk in ("novelty", "in_dist_support", "distortion_kl"):
                col = f"{args.diagnostics_prefix}{dk}"
                if col in adata_out.obs:
                    extra[col] = np.asarray(adata_out.obs[col], dtype=np.float32)
    else:
        if args.diagnostics_prefix:
            res = model.transform_with_diagnostics(obj, compute_ift=False, return_diagnostics=True)
            coords = res["Y"]
            for dk in ("novelty", "in_dist_support", "distortion_kl"):
                if dk in res:
                    extra[f"{args.diagnostics_prefix}{dk}"] = np.asarray(res[dk])
        else:
            coords = model.transform(obj)

    _save_output(args.output, coords, key_added=args.key_added, adata=adata_out, extra=extra or None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    ap = argparse.ArgumentParser(prog="meridian", description="MERIDIAN manifold embedding CLI.")
    ap.add_argument("--version", action="version", version=f"meridian-embed {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser("embed", help="Fit MERIDIAN and write embedding coordinates.")
    p_emb.add_argument("input", help="Input path (.h5ad, .pbx, .npy, .npz, .csv, .tsv) or HTTP(S) .pbx URL.")
    p_emb.add_argument("-o", "--output", required=True, help="Output path (.h5ad, .npy, .npz, .csv, .tsv).")
    p_emb.add_argument("--use-rep", default=None, help="Key in adata.obsm (e.g. X_pca) or 'X'.")
    p_emb.add_argument("--neighbors-key", default=None, help="Scanpy neighbors key in adata.obsp.")
    p_emb.add_argument("--key-added", default="X_meridian", help="Key written to adata.obsm or .npz.")
    p_emb.add_argument("--npz-key", default=None, help="Array key when reading .npz files.")
    p_emb.add_argument("--n-components", type=int, default=2, help="Output embedding dimension (>= 2).")
    p_emb.add_argument("--n-neighbors", type=int, default=15, help="Local neighborhood size.")
    p_emb.add_argument("--metric", default=None, help="Distance metric (euclidean, cosine, correlation, precomputed).")
    p_emb.add_argument("--n-epochs", type=int, default=700, help="Maximum optimization epochs.")
    p_emb.add_argument("--n-jobs", type=int, default=None, help="CPU thread limit (-1 for all cores).")
    p_emb.add_argument("--device", default="auto", help="Execution device (auto, cpu, cuda).")
    p_emb.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_emb.add_argument("--save-model", default=None, help="Optional path to save fitted MERIDIAN model.")
    p_emb.set_defaults(func=_cmd_embed)

    p_tr = sub.add_parser("transform", help="Project new observations onto a saved MERIDIAN model.")
    p_tr.add_argument("input", help="Query path (.h5ad, .pbx, .npy, .npz, .csv, .tsv) or HTTP(S) .pbx URL.")
    p_tr.add_argument("--load-model", required=True, help="Saved MERIDIAN model path.")
    p_tr.add_argument("-o", "--output", required=True, help="Output path (.h5ad, .npy, .npz, .csv, .tsv).")
    p_tr.add_argument("--use-rep", default=None, help="Key in adata.obsm (e.g. X_pca) or 'X'.")
    p_tr.add_argument("--key-added", default="X_meridian", help="Key written to adata.obsm or .npz.")
    p_tr.add_argument("--npz-key", default=None, help="Array key when reading .npz files.")
    p_tr.add_argument("--diagnostics-prefix", default=None, help="Prefix for OOD diagnostics in adata.obs/.npz.")
    p_tr.add_argument("--n-jobs", type=int, default=None, help="Override CPU thread limit.")
    p_tr.add_argument("--device", default=None, help="Override device (cpu, cuda, auto).")
    p_tr.set_defaults(func=_cmd_transform)

    return ap


def main(argv: list[str] | None = None) -> int:
    from ._pbx import PbxError

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        FileNotFoundError, OSError, ValueError, KeyError, RuntimeError,
        TypeError, EOFError, pickle.PickleError, zipfile.BadZipFile, PbxError,
    ) as exc:
        print(f"meridian: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
