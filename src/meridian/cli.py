"""Command-line interface for MERIDIAN (`meridian embed`, `meridian transform`)."""
from __future__ import annotations

import argparse
import csv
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


def _load_delimited(path: str, delimiter: str, has_header: bool = False) -> np.ndarray:
    """Load a numeric CSV/TSV matrix, skipping leading blank lines and explicit or auto-detected header rows."""
    def _split_tokens(line_str: str) -> list[str]:
        rows = list(csv.reader([line_str], delimiter=delimiter))
        return [t.strip() for t in (rows[0] if rows else [])]

    def _non_num_count(toks: list[str]) -> int:
        bad = 0
        for t in toks:
            try:
                float(t)
            except ValueError:
                bad += 1
        return bad

    first_idx = -1
    first_line = ""
    second_line = ""
    with open(path, "r", encoding="utf-8-sig") as fh:
        for idx, line in enumerate(fh):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            if first_idx < 0:
                first_idx = idx
                first_line = raw
            else:
                second_line = raw
                break

    toks0 = _split_tokens(first_line) if first_idx >= 0 else []
    toks1 = _split_tokens(second_line) if second_line else []
    if len(toks0) >= 2:
        lead0 = toks0[0].strip('"').strip("'").strip()
        if lead0 == "" or lead0.lower().startswith("unnamed:"):
            raise ValueError(
                f"Detected a leading row-index column in {path!r} (e.g. pandas DataFrame.to_csv() default index=True). "
                "Re-save without the index column (df.to_csv(..., index=False)) before running meridian."
            )

    skip = (first_idx + 1) if (has_header and first_idx >= 0) else 0
    if not has_header and first_idx >= 0:
        n0 = len(toks0)
        bad0 = _non_num_count(toks0)
        if bad0 == n0 and n0 > 0:
            skip = first_idx + 1
        elif bad0 > 0 and toks1:
            n1 = len(toks1)
            bad1 = _non_num_count(toks1)
            if bad1 == 0 and n1 > 0:
                skip = first_idx + 1

    if skip > 0 and toks1 and len(toks0) < len(toks1):
        raise ValueError(
            f"Header in {path!r} has fewer columns ({len(toks0)}) than data rows ({len(toks1)}), "
            "indicating a leading row-index column (e.g. R write.table()). Drop row names before running meridian."
        )
    try:
        arr = np.loadtxt(path, delimiter=delimiter, dtype=np.float32, skiprows=skip, encoding="utf-8-sig")
    except ValueError as exc:
        raise ValueError(
            f"Failed to parse numeric matrix from {path!r} (if the file contains a non-numeric row-name column, drop it first): {exc}"
        ) from exc
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _load_input(path: str, npz_key: str | None = None, has_header: bool = False):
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
        return "array", _load_delimited(path, "\t", has_header=has_header)
    if lower.endswith(".csv"):
        return "array", _load_delimited(path, ",", has_header=has_header)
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
    kind, obj = _load_input(args.input, npz_key=args.npz_key, has_header=bool(getattr(args, "has_header", False)))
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

    kind, obj = _load_input(args.input, npz_key=args.npz_key, has_header=bool(getattr(args, "has_header", False)))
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
    p_emb.add_argument("--has-header", action="store_true", help="Skip the first header row when reading .csv/.tsv inputs.")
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
    p_tr.add_argument("--has-header", action="store_true", help="Skip the first header row when reading .csv/.tsv inputs.")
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
