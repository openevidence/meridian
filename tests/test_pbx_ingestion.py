"""Self-contained PyTorch-free tests for zero-dependency PBX v1 (.pbx) ingestion."""
from __future__ import annotations

import base64
import functools
import http.server
import json
import struct
import sys
import threading
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from meridian import MERIDIAN, load_pbx
from meridian._pbx import (
    CODEC_DEFLATE,
    ESCAPE,
    HEADER,
    HEADER_LENGTH,
    MAGIC,
    PbxError,
    PbxReader,
    is_pbx_source,
)
from meridian.megascale import fit_meridian_megascale, project_atlas


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _deflate_raw(data: bytes) -> bytes:
    co = zlib.compressobj(level=6, wbits=-15)
    return co.compress(data) + co.flush()


def _encode_shard(mat_csr: sparse.csr_matrix, width: int, val_to_code: dict[float, int]) -> bytes:
    rows = mat_csr.shape[0]
    sizes = np.diff(mat_csr.indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx = mat_csr.indices.astype(dt)
    gaps = np.empty_like(idx)
    if idx.size:
        gaps[0] = idx[0]
        if idx.size > 1:
            gaps[1:] = idx[1:] - idx[:-1]
    vals = mat_csr.data.astype("<f4")
    codes = np.empty(vals.size, dtype=np.uint8)
    escapes = []
    for i, v in enumerate(vals.tolist()):
        c = val_to_code.get(v, ESCAPE)
        codes[i] = c
        if c == ESCAPE:
            escapes.append(v)
    parts = [_shuffle(sizes), _shuffle(gaps), codes.tobytes()]
    if escapes:
        parts.append(_shuffle(np.asarray(escapes, dtype="<f4")))
    return b"".join(parts)


def _write_synthetic_pbx(
    path: Path,
    counts_csr: sparse.csr_matrix,
    *,
    latent: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    clusters: tuple[np.ndarray, list[str]] | None = None,
    gene_svg: tuple[np.ndarray, np.ndarray, list[str]] | None = None,
    extra_blocks: dict[str, np.ndarray] | None = None,
    meta: dict | None = None,
) -> Path:
    """Write a spec-compliant PBX1 v1 binary file using pure stdlib + numpy."""
    csr = counts_csr.tocsr().astype(np.float32)
    csc = csr.tocsc().astype(np.float32)
    n_cells, n_genes = csr.shape

    # Build 255-entry dictionary of commonest values
    uniq, cnts = np.unique(csr.data, return_counts=True) if csr.nnz else (np.empty(0, np.float32), np.empty(0, np.int64))
    order = np.argsort(-cnts)[:255]
    dict_vals = uniq[order].astype("<f4")
    val_to_code = {float(v): i for i, v in enumerate(dict_vals.tolist())}

    payload = bytearray()
    def _append_block(blob: bytes) -> tuple[int, int, int]:
        pad = (-len(payload)) % 8
        if pad:
            payload.extend(b"\x00" * pad)
        off = len(payload)
        payload.extend(blob)
        return off, len(blob), zlib.crc32(blob) & 0xFFFFFFFF

    blocks = []
    def _add_array_block(name: str, arr_name: str, arr: np.ndarray, dtype_key: str, *, categories=None):
        raw = _shuffle(arr)
        packed = _deflate_raw(raw)
        off, sz, crc = _append_block(packed)
        blk = {
            "name": name,
            "codec": CODEC_DEFLATE,
            "offset": off,
            "size": sz,
            "raw": len(raw),
            "crc": crc,
            "arrays": [{
                "name": arr_name,
                "dtype": dtype_key,
                "shape": list(arr.shape),
                "filter": "shuffle" if arr.dtype.itemsize > 1 else "none",
                "at": 0,
                "bytes": len(raw),
            }],
        }
        if categories is not None:
            blk["categories"] = list(categories)
        blocks.append(blk)

    if xy is not None:
        _add_array_block("cell/xy", "xy", np.asarray(xy, dtype="<f4"), "f32")
    if clusters is not None:
        codes, cats = clusters
        _add_array_block("cell/cluster", "cluster", np.asarray(codes, dtype=np.uint8), "u8", categories=cats)
    if latent is not None:
        _add_array_block("latent", "latent", np.asarray(latent, dtype="<f4"), "f32")
    if extra_blocks:
        for bname, barr in extra_blocks.items():
            _add_array_block(bname, bname.split("/")[-1], np.asarray(barr, dtype="<f4"), "f32")
    if gene_svg is not None:
        qval, cat_codes, cat_names = gene_svg
        q_arr = np.asarray(qval, dtype="<f8")
        c_arr = np.asarray(cat_codes, dtype=np.uint8)
        raw_q = _shuffle(q_arr)
        raw_c = c_arr.tobytes()
        raw = raw_q + raw_c
        packed = _deflate_raw(raw)
        off, sz, crc = _append_block(packed)
        blocks.append({
            "name": "gene/svg",
            "codec": CODEC_DEFLATE,
            "offset": off,
            "size": sz,
            "raw": len(raw),
            "crc": crc,
            "categories": list(cat_names),
            "arrays": [
                {"name": "qval", "dtype": "f64", "shape": list(q_arr.shape), "filter": "shuffle", "at": 0, "bytes": len(raw_q)},
                {"name": "category", "dtype": "u8", "shape": list(c_arr.shape), "filter": "none", "at": len(raw_q), "bytes": len(raw_c)},
            ],
        })

    # Gene shards (deflate-raw)
    g_width = 2 if n_cells <= 65536 else 4
    g_starts = (list(range(0, n_genes, 16)) + [n_genes]) if n_genes > 0 else [0]
    g_off, g_sz, g_raw, g_val, g_crc = [], [], [], [], []
    for i in range(len(g_starts) - 1):
        a, b = g_starts[i], g_starts[i + 1]
        sub = csc[:, a:b].T.tocsr()
        raw = _encode_shard(sub, g_width, val_to_code)
        packed = _deflate_raw(raw)
        off, sz, crc = _append_block(packed)
        g_off.append(off); g_sz.append(sz); g_raw.append(len(raw)); g_val.append(int(sub.nnz)); g_crc.append(crc)

    # Cell chunks (deflate-raw so pure-stdlib tests work with or without zstandard)
    c_width = 2 if n_genes <= 65536 else 4
    c_starts = (list(range(0, n_cells, 32)) + [n_cells]) if n_cells > 0 else [0]
    c_off, c_sz, c_raw, c_val, c_crc = [], [], [], [], []
    for i in range(len(c_starts) - 1):
        a, b = c_starts[i], c_starts[i + 1]
        sub = csr[a:b]
        raw = _encode_shard(sub, c_width, val_to_code)
        packed = _deflate_raw(raw)
        off, sz, crc = _append_block(packed)
        c_off.append(off); c_sz.append(sz); c_raw.append(len(raw)); c_val.append(int(sub.nnz)); c_crc.append(crc)

    directory = {
        "format": "pbx",
        "version": 1,
        "meta": meta or {"modality": "rna", "species": "synthetic"},
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(dict_vals.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": {"codec": CODEC_DEFLATE, "index_width": g_width, "start": g_starts, "offset": g_off, "size": g_sz, "raw": g_raw, "values": g_val, "crc": g_crc},
            "cells": {"codec": CODEC_DEFLATE, "index_width": c_width, "start": c_starts, "offset": c_off, "size": c_sz, "raw": c_raw, "values": c_val, "crc": c_crc},
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_offset = HEADER_LENGTH
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    data_offset = (dir_offset + len(dir_packed) + 7) & ~7
    file_length = data_offset + len(payload)
    front_length = data_offset
    flags = 4 if latent is not None else 0

    hdr_body = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, 1, HEADER_LENGTH, flags, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    header = HEADER.pack(
        MAGIC, 1, HEADER_LENGTH, flags, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length, hdr_crc,
    )
    out = bytearray(header)
    out.extend(dir_packed)
    out.extend(b"\x00" * (data_offset - len(out)))
    out.extend(payload)
    path.write_bytes(bytes(out))
    return path


def _make_clustered_data(seed: int = 7, n: int = 80, d_lat: int = 8, n_genes: int = 24):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 4.0, size=(4, d_lat))
    labels = np.arange(n) % 4
    X_lat = (centers[labels] + 0.3 * rng.normal(size=(n, d_lat))).astype(np.float32)
    # Positive sparse counts with 4 distinct gene programs + escape float values
    rates = np.full((4, n_genes), 0.05, dtype=np.float64)
    for k in range(4):
        rates[k, k * (n_genes // 4) : (k + 1) * (n_genes // 4)] = 3.0
    counts = rng.poisson(rates[labels]).astype(np.float32)
    counts[0, 0] = 123.456  # exercises escape path if needed
    xy = rng.normal(size=(n, 2)).astype(np.float32)
    cats = ["T_cell", "B_cell", "Mono", "NK"]
    return X_lat, sparse.csr_matrix(counts), xy, (labels.astype(np.uint8), cats)


def test_pbx_latent_and_counts_bit_exact_fit_transform_partial_fit_megascale(tmp_path, monkeypatch):
    """MERIDIAN fit/transform/transform_with_diagnostics/partial_fit/megascale match raw arrays bit-for-bit."""
    # Force pure-stdlib fallback (panbiota_atlas absent)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)

    X_lat, C_csr, xy, clust = _make_clustered_data(seed=7, n=80)
    X_lat_q, C_csr_q, xy_q, clust_q = _make_clustered_data(seed=99, n=20)

    p_lat = _write_synthetic_pbx(tmp_path / "ref_lat.pbx", C_csr, latent=X_lat, xy=xy, clusters=clust)
    p_lat_q = _write_synthetic_pbx(tmp_path / "qry_lat.pbx", C_csr_q, latent=X_lat_q, xy=xy_q, clusters=clust_q)
    p_cnt = _write_synthetic_pbx(tmp_path / "ref_cnt.pbx", C_csr, latent=None, xy=xy, clusters=clust)
    p_cnt_q = _write_synthetic_pbx(tmp_path / "qry_cnt.pbx", C_csr_q, latent=None, xy=xy_q, clusters=clust_q)

    assert is_pbx_source(p_lat) and is_pbx_source(str(p_cnt))
    assert not is_pbx_source(X_lat) and not is_pbx_source(C_csr)

    # 1. load_pbx metadata + provenance + gene-shard fallback bit-identity
    X_ld, meta = load_pbx(p_lat, return_metadata=True)
    assert meta["feature_source"] == "latent" and len(meta["sha256"]) == 64
    np.testing.assert_array_equal(X_ld, X_lat)
    np.testing.assert_array_equal(meta["xy"], xy)
    assert list(meta["cluster"][:4]) == ["T_cell", "B_cell", "Mono", "NK"]

    C_ld, meta_c = load_pbx(p_cnt, return_metadata=True)
    assert meta_c["feature_source"] == "counts"
    assert sparse.isspmatrix_csr(C_ld)
    np.testing.assert_array_equal(C_ld.toarray(), C_csr.toarray())
    with PbxReader(p_cnt) as r:
        np.testing.assert_array_equal(r.read_counts_csr(force_gene_fallback=True).toarray(), C_csr.toarray())

    # 2. Latent .pbx: exact 0.0 same-file parity on fit, transform, transform_with_diagnostics, partial_fit
    m_arr = MERIDIAN(device="cpu", seed=11, n_epochs=40).fit(X_lat)
    m_pbx = MERIDIAN(device="cpu", seed=11, n_epochs=40).fit(p_lat)
    assert float(np.abs(m_pbx.embedding_ - m_arr.embedding_).max()) == 0.0
    assert float(np.abs(m_pbx.transform(p_lat) - m_arr.transform(X_lat)).max()) == 0.0

    d_arr = m_arr.transform_with_diagnostics(X_lat, compute_ift=False, return_diagnostics=True)
    d_pbx = m_pbx.transform_with_diagnostics(p_lat, compute_ift=False, return_diagnostics=True)
    for k in ("Y", "novelty", "in_dist_support", "distortion_kl"):
        assert float(np.abs(d_pbx[k] - d_arr[k]).max()) == 0.0

    m_arr.partial_fit(X_lat)
    m_pbx.partial_fit(p_lat)
    assert float(np.abs(m_pbx.embedding_ - m_arr.embedding_).max()) == 0.0

    # 3. Counts-only CSR .pbx: exact 0.0 cross-file parity on fit_transform, transform, partial_fit
    mc_arr = MERIDIAN(device="cpu", seed=13, n_epochs=40)
    mc_pbx = MERIDIAN(device="cpu", seed=13, n_epochs=40)
    yc_arr = mc_arr.fit_transform(C_csr)
    yc_pbx = mc_pbx.fit_transform(p_cnt)
    assert float(np.abs(yc_pbx - yc_arr).max()) == 0.0
    assert float(np.abs(mc_pbx.transform(p_cnt_q) - mc_arr.transform(C_csr_q)).max()) == 0.0
    mc_arr.partial_fit(C_csr_q)
    mc_pbx.partial_fit(p_cnt_q)
    assert float(np.abs(mc_pbx.embedding_ - mc_arr.embedding_).max()) == 0.0

    # 4. Megascale fit_meridian_megascale + project_atlas direct same-file .pbx parity
    mm_arr = fit_meridian_megascale(MERIDIAN(device="cpu", seed=5, n_epochs=30, atlas_size=40), X_lat, atlas_size=40, n_polish_epochs=0)
    mm_pbx = fit_meridian_megascale(MERIDIAN(device="cpu", seed=5, n_epochs=30, atlas_size=40), p_lat, atlas_size=40, n_polish_epochs=0)
    assert float(np.abs(mm_pbx.embedding_ - mm_arr.embedding_).max()) == 0.0
    pa_arr = project_atlas(mm_arr, X_lat, diagnostics=True)
    pa_pbx = project_atlas(mm_pbx, p_lat, diagnostics=True)
    assert float(np.abs(pa_pbx["Y"] - pa_arr["Y"]).max()) == 0.0
    assert float(np.abs(pa_pbx["novelty"] - pa_arr["novelty"]).max()) == 0.0


def test_pbx_crc32_corruption_rejected(tmp_path):
    """Corrupting header, directory, or payload bytes must fail closed with PbxError."""
    X_lat, C_csr, _, _ = _make_clustered_data(seed=3, n=24)
    p = _write_synthetic_pbx(tmp_path / "good.pbx", C_csr, latent=X_lat)
    raw = bytearray(p.read_bytes())

    # 1. Corrupt header byte
    bad_hdr = bytearray(raw); bad_hdr[16] ^= 0xFF
    p_hdr = tmp_path / "bad_hdr.pbx"; p_hdr.write_bytes(bytes(bad_hdr))
    with pytest.raises(PbxError, match="header CRC-32"):
        load_pbx(p_hdr)

    # 2. Corrupt directory byte
    bad_dir = bytearray(raw); bad_dir[HEADER_LENGTH + 2] ^= 0xFF
    p_dir = tmp_path / "bad_dir.pbx"; p_dir.write_bytes(bytes(bad_dir))
    with pytest.raises(PbxError, match="directory CRC-32"):
        load_pbx(p_dir)

    # 3. Corrupt data block byte
    bad_blk = bytearray(raw); bad_blk[-1] ^= 0xFF
    p_blk = tmp_path / "bad_blk.pbx"; p_blk.write_bytes(bytes(bad_blk))
    with pytest.raises(PbxError, match="CRC-32"):
        load_pbx(p_blk, use_latent=False)


def test_pbx_http_url_range_and_non_range_servers(tmp_path, monkeypatch):
    """HTTP URL ingestion works identically on both 206 Range and plain 200 OK HTTP servers."""
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    X_lat, C_csr, xy, clust = _make_clustered_data(seed=17, n=48)
    p_lat = _write_synthetic_pbx(tmp_path / "remote.pbx", C_csr, latent=X_lat, xy=xy, clusters=clust)

    class _RangeHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            fpath = Path(self.translate_path(self.path))
            if rng_hdr and rng_hdr.startswith("bytes=") and fpath.is_file():
                data = fpath.read_bytes()
                a_s, b_s = rng_hdr[6:].split("-", 1)
                a = int(a_s)
                b = min(int(b_s), len(data) - 1) if b_s else len(data) - 1
                chunk = data[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            super().do_GET()

    class _Plain200Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    ref_emb = MERIDIAN(device="cpu", seed=2, n_epochs=30).fit_transform(X_lat)
    for handler_cls in (_RangeHandler, _Plain200Handler):
        handler = functools.partial(handler_cls, directory=str(tmp_path))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            for scheme in ("http", "HTTP"):
                url = f"{scheme}://127.0.0.1:{srv.server_address[1]}/remote.pbx"
                assert is_pbx_source(url)
                emb = MERIDIAN(device="cpu", seed=2, n_epochs=30).fit_transform(url)
                assert float(np.abs(emb - ref_emb).max()) == 0.0
        finally:
            srv.shutdown()
            srv.server_close()


def test_embed_anndata_direct_pbx_path(tmp_path, monkeypatch):
    """embed_anndata accepts a .pbx path directly, preserving latent precedence and SHA-256 provenance."""
    pytest.importorskip("anndata")
    pytest.importorskip("pandas")
    from meridian.anndata import embed_anndata

    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    X_lat, C_csr, xy, clust = _make_clustered_data(seed=21, n=48)
    n_g = C_csr.shape[1]
    svg_cats = ["none", "hotspot", "gradient"]
    svg_codes = (np.arange(n_g) % len(svg_cats)).astype(np.uint8)
    svg_q = np.linspace(0.001, 0.5, n_g, dtype=np.float64)
    p_lat = _write_synthetic_pbx(
        tmp_path / "ad_lat.pbx", C_csr, latent=X_lat, xy=xy, clusters=clust,
        gene_svg=(svg_q, svg_codes, svg_cats),
    )

    with PbxReader(p_lat) as r:
        d_out = r.to_dict(load_counts=False)
        assert list(d_out["var"]["svg_category"][:3]) == svg_cats

    ad_out = embed_anndata(p_lat, device="cpu", seed=0, n_epochs=25)
    assert ad_out is not None
    assert ad_out.obsm["X_meridian"].shape == (48, 2)
    assert np.all(np.isfinite(ad_out.obsm["X_meridian"]))
    assert ad_out.uns["meridian"]["params"]["source"] == "obsm:X_latent"
    assert len(ad_out.uns["meridian_provenance"]["input_sha256"]) == 64
    assert list(ad_out.var["svg_category"].cat.categories) == svg_cats
    assert list(ad_out.var["svg_category"].iloc[:3]) == svg_cats


def test_pbx_truncation_and_oob_offsets_raise_pbx_error(tmp_path):
    """Short-EOF truncated files and out-of-bounds / uint32-overflow offsets must raise PbxError cleanly."""
    X_lat, C_csr, _, _ = _make_clustered_data(seed=31, n=32)
    p = _write_synthetic_pbx(tmp_path / "full.pbx", C_csr, latent=X_lat)
    raw = p.read_bytes()

    # 1. Short-EOF truncated header (< 64 bytes)
    p_sh = tmp_path / "short_hdr.pbx"
    p_sh.write_bytes(raw[:20])
    with pytest.raises(PbxError, match="Not a PBX v1 file"):
        load_pbx(p_sh)

    # 2. Short-EOF truncated file (valid header CRC, but file cut 16 bytes short of file_length!)
    p_cut = tmp_path / "cut_eof.pbx"
    p_cut.write_bytes(raw[:-16])
    with pytest.raises(PbxError, match="Truncated PBX file"):
        load_pbx(p_cut)

    # 3. Out-of-bounds / uint32-overflow directory offset inside a valid-CRC header
    h = list(HEADER.unpack(raw[:HEADER_LENGTH]))
    h[6] = 0xFFFFFFFF  # dir_offset = uint32 max -> offset + size > file_length
    hdr_body = struct.pack("<8sHHIQIIIIIIQI", *h[:13])
    h[13] = zlib.crc32(hdr_body) & 0xFFFFFFFF
    p_oob = tmp_path / "oob_dir.pbx"
    p_oob.write_bytes(HEADER.pack(*h) + raw[HEADER_LENGTH:])
    with pytest.raises(PbxError, match="out of bounds"):
        load_pbx(p_oob)

    # 4. Out-of-bounds negative / overflowing block offset in an open reader
    with PbxReader(p) as r:
        r.blocks["latent"]["offset"] = -8
        with pytest.raises(PbxError, match="out of bounds"):
            r.latent()
        r.blocks["latent"]["offset"] = 1 << 40
        with pytest.raises(PbxError, match="out of bounds"):
            r.latent()


def test_pbx_proteomics_nan_preservation_and_barcode_umis_alignment(tmp_path, monkeypatch):
    """NaN missing intensities in float/proteomics .pbx survive bit-for-bit, and cell/barcode & n_umis align under slicing."""
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    rng = np.random.default_rng(44)
    n_cells, n_genes = 24, 12
    mat = rng.uniform(1.0, 10.0, size=(n_cells, n_genes)).astype(np.float32)
    mat[0, 1] = np.nan
    mat[5, 7] = np.nan
    mat[19, 3] = np.nan
    C = sparse.csr_matrix(mat)

    p = _write_synthetic_pbx(tmp_path / "prot_nan.pbx", C, latent=None, meta={"modality": "proteomics"})
    # Verify both cell-chunk and deflate-raw gene-shard paths preserve exact NaN positions (never silently zeroed!)
    with PbxReader(p) as r:
        c_cell = r.read_counts_csr(force_gene_fallback=False).toarray()
        c_gene = r.read_counts_csr(force_gene_fallback=True).toarray()
    nan_mask = np.isnan(mat)
    assert np.array_equal(np.isnan(c_cell), nan_mask)
    assert np.array_equal(np.isnan(c_gene), nan_mask)
    np.testing.assert_array_equal(c_cell[~nan_mask], mat[~nan_mask])
    np.testing.assert_array_equal(c_gene[~nan_mask], mat[~nan_mask])

    # MERIDIAN.fit() must fail closed on NaN counts rather than silently zeroing or producing garbage
    with pytest.raises(ValueError, match="NaN or Inf"):
        MERIDIAN(device="cpu", seed=0).fit(p)

    # Verify barcode + n_umis alignment on sliced clean dataset
    clean_mat = np.where(nan_mask, 1.0, mat).astype(np.float32)
    p_cln = _write_synthetic_pbx(tmp_path / "clean_umis.pbx", sparse.csr_matrix(clean_mat), latent=None)
    with PbxReader(p_cln) as r:
        bcs = r.barcodes()
        assert len(bcs) == n_cells
        d = r.to_dict(load_counts=True)
        row_sums = np.asarray(d["X"].sum(axis=1)).ravel()
        sl = slice(4, 14)
        np.testing.assert_allclose(row_sums[sl], clean_mat[sl].sum(axis=1), rtol=1e-5)
        assert bcs[sl] == [str(i) for i in range(4, 14)]


def test_pbx_strips_all_7_held_back_legacy_blocks_and_delegates_to_panbiota_pbx(tmp_path, monkeypatch):
    """All 7 held-back legacy blocks and meta['flow'] must never be exposed; panbiota_pbx delegation works cleanly."""
    import types

    X_lat, C_csr, xy, clust = _make_clustered_data(seed=55, n=24)
    held_back_short = ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate")
    extra = {f"cell/{nm}": np.arange(24, dtype=np.float32) for nm in held_back_short}
    p = _write_synthetic_pbx(
        tmp_path / "legacy.pbx",
        C_csr,
        latent=X_lat,
        xy=xy,
        clusters=clust,
        extra_blocks=extra,
        meta={"modality": "rna", "packer": "1.0.0", "flow": {"deprecated": True}},
    )

    monkeypatch.setitem(sys.modules, "panbiota_pbx", None)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    with PbxReader(p) as r:
        for nm in held_back_short:
            assert f"cell/{nm}" not in r.blocks
            assert nm not in r.cell_columns
        assert "flow" not in r.meta
        d = r.to_dict(load_counts=False)
        for nm in held_back_short:
            assert nm not in d["obs"] and f"X_{nm}" not in d["obsm"]
        assert "flow" not in d["uns"]["pbx"]
        if "anndata" in sys.modules or pytest.importorskip("anndata"):
            ad = r.to_anndata(load_counts=False)
            for nm in held_back_short:
                assert nm not in ad.obs.columns and f"X_{nm}" not in ad.obsm
            assert "flow" not in ad.uns["pbx"]

    _, meta = load_pbx(p, return_metadata=True)
    assert "flow" not in meta["meta"]
    for nm in held_back_short:
        assert nm not in meta

    # Verify delegation preference to `panbiota_pbx.open_pbx` when installed!
    called = []
    class _FakePbx:
        n_cells, n_genes = 24, C_csr.shape[1]
        meta = {"modality": "rna", "flow": {"drop": True}}
        obsm = {"X_latent": X_lat, "X_meridian": xy}
        obs = {"cluster": np.asarray(clust[1])[clust[0]]}
        def to_csr(self):
            return C_csr
        def close(self):
            called.append("closed")

    fake_mod = types.ModuleType("panbiota_pbx")
    fake_mod.open_pbx = lambda src: (called.append(src) or _FakePbx())
    monkeypatch.setitem(sys.modules, "panbiota_pbx", fake_mod)
    X_del, meta_del = load_pbx(p, return_metadata=True)
    assert called == [str(p), "closed"]
    assert meta_del["feature_source"] == "latent" and "flow" not in meta_del["meta"]
    np.testing.assert_array_equal(X_del, X_lat)


def _pack_raw_pbx(n_cells: int, n_genes: int, directory: dict, payload: bytes, extra_file_length: int = 0) -> bytes:
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_offset = HEADER_LENGTH
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    data_offset = (dir_offset + len(dir_packed) + 7) & ~7
    file_length = data_offset + len(payload) + extra_file_length
    hdr_body = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, 1, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, data_offset,
    )
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    hdr = HEADER.pack(
        MAGIC, 1, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, data_offset, hdr_crc,
    )
    out = bytearray(hdr)
    out.extend(dir_packed)
    out.extend(b"\x00" * (data_offset - len(out)))
    out.extend(payload)
    return bytes(out)


def _pack_raw_shard(sizes_l, gaps_l, codes_l, width: int = 2) -> tuple[bytes, int, int]:
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    raw = _shuffle(np.asarray(sizes_l, dtype="<u4")) + _shuffle(np.asarray(gaps_l, dtype=dt)) + np.asarray(codes_l, dtype=np.uint8).tobytes()
    pk = _deflate_raw(raw)
    return pk, len(raw), zlib.crc32(pk) & 0xFFFFFFFF


def test_pbx_adversarial_oob_indices_starts_categories_http_eof_and_open_reader(tmp_path, monkeypatch):
    """Adversarial shard indices, malformed starts, OOB category codes, rheon_ sources, HTTP short-EOF, and open PbxReader."""
    from meridian._pbx import read_pbx

    monkeypatch.setitem(sys.modules, "panbiota_pbx", None)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    b64_one = base64.b64encode(np.array([1.0], dtype="<f4").tobytes()).decode("ascii")

    # 1. P0-1: Gene-shard u16 OOB (999 >= n_cells=4) & u32 >= 2^31 wrap -> PbxError (zero SIGSEGV!)
    for tag, gap0, width in (("gene_oob_u16", 999, 2), ("gene_u32_wrap", 0x80000005, 4)):
        pk, rl, crc = _pack_raw_shard([1] * 8, [gap0] + [0] * 7, [0] * 8, width=width)
        d = {"format": "pbx", "version": 1, "meta": {}, "blocks": [], "counts": {
            "dictionary": b64_one, "escape": 255,
            "genes": {"codec": 2, "index_width": width, "start": [0, 8], "offset": [0], "size": [len(pk)], "raw": [rl], "values": [8], "crc": [crc]},
        }}
        fp = tmp_path / f"{tag}.pbx"
        fp.write_bytes(_pack_raw_pbx(4, 8, d, pk))
        with pytest.raises(PbxError, match="Out-of-bounds cell index"):
            load_pbx(fp)

    # 2. P0-1: Cell-chunk u16 OOB & u32 >= 2^31 wrap -> PbxError
    for tag, gap0, width in (("cell_oob_u16", 999, 2), ("cell_u32_wrap", 0x80000005, 4)):
        pk, rl, crc = _pack_raw_shard([1] * 8, [gap0] + [0] * 7, [0] * 8, width=width)
        d = {"format": "pbx", "version": 1, "meta": {}, "blocks": [], "counts": {
            "dictionary": b64_one, "escape": 255,
            "cells": {"codec": 2, "index_width": width, "start": [0, 8], "offset": [0], "size": [len(pk)], "raw": [rl], "values": [8], "crc": [crc]},
        }}
        fp = tmp_path / f"{tag}.pbx"
        fp.write_bytes(_pack_raw_pbx(8, 8, d, pk))
        with pytest.raises(PbxError, match="Out-of-bounds gene index"):
            load_pbx(fp)

    # 3. P1-1: Malformed starts (short [0, 4], zero [0, 0], long [0, 40]), short metadata lists, negative values -> PbxError
    pk0, rl0, crc0 = _pack_raw_shard([1] * 4, [0] * 4, [0] * 4, width=2)
    for tag, tbl in (
        ("short_starts", {"codec": 2, "index_width": 2, "start": [0, 4], "offset": [0], "size": [len(pk0)], "raw": [rl0], "values": [4], "crc": [crc0]}),
        ("long_starts", {"codec": 2, "index_width": 2, "start": [0, 40], "offset": [0], "size": [len(pk0)], "raw": [rl0], "values": [4], "crc": [crc0]}),
        ("bad_meta_len", {"codec": 2, "index_width": 2, "start": [0, 5, 10], "offset": [0], "size": [len(pk0)], "raw": [rl0], "values": [4], "crc": [crc0]}),
        ("neg_values", {"codec": 2, "index_width": 2, "start": [0, 10], "offset": [0], "size": [len(pk0)], "raw": [rl0], "values": [-1], "crc": [crc0]}),
    ):
        d = {"format": "pbx", "version": 1, "meta": {}, "blocks": [], "counts": {"dictionary": b64_one, "escape": 255, "cells": tbl}}
        fp = tmp_path / f"{tag}.pbx"
        fp.write_bytes(_pack_raw_pbx(10, 8, d, pk0))
        with pytest.raises(PbxError):
            load_pbx(fp)

    # 4. P1-1 / P2-1: OOB positive (u8=99) & signed negative (i8=-1) category codes -> PbxError; rheon_ source & meta['tools']['rheon'] stripped!
    for tag, dtype_k, vals_c in (("cat_oob_pos", "u8", np.array([0, 99, 1, 0], dtype=np.uint8)), ("cat_oob_neg", "i8", np.array([0, -1, 1, 0], dtype=np.int8))):
        raw_c = vals_c.tobytes()
        pk_c = _deflate_raw(raw_c)
        d = {
            "format": "pbx", "version": 1, "meta": {"tools": {"rheon": "0.1", "vernier": "0.9"}},
            "blocks": [
                {"name": "cell/cluster", "codec": 2, "offset": 0, "size": len(pk_c), "raw": len(raw_c), "crc": zlib.crc32(pk_c) & 0xFFFFFFFF,
                 "categories": ["A", "B"], "arrays": [{"name": "cluster", "dtype": dtype_k, "shape": [4], "filter": "none", "at": 0, "bytes": len(raw_c)}]},
                {"name": "cell/custom_score", "source": "rheon_trajectory_score", "codec": 2, "offset": 0, "size": len(pk_c), "raw": len(raw_c),
                 "crc": zlib.crc32(pk_c) & 0xFFFFFFFF, "arrays": [{"name": "custom_score", "dtype": dtype_k, "shape": [4], "filter": "none", "at": 0, "bytes": len(raw_c)}]},
            ],
        }
        fp = tmp_path / f"{tag}.pbx"
        fp.write_bytes(_pack_raw_pbx(4, 4, d, pk_c))
        with PbxReader(fp) as r:
            assert "cell/custom_score" not in r.blocks
            assert "rheon" not in r.meta.get("tools", {})
            with pytest.raises(PbxError, match="category code out of bounds"):
                r.cell_column("cluster")
            with pytest.raises(PbxError, match="category code out of bounds"):
                r.to_dict(load_counts=False)

    # 5. P2-2: Tail-truncated .pbx over HTTP 200 OK must raise PbxError (matching local disk!)
    X_lat, C_csr, xy, clust = _make_clustered_data(seed=61, n=32)
    p_ok = _write_synthetic_pbx(tmp_path / "ok_http.pbx", C_csr, latent=X_lat, xy=xy, clusters=clust)
    (tmp_path / "trunc_http.pbx").write_bytes(p_ok.read_bytes()[:-16])

    class _Plain200(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Plain200, directory=str(tmp_path)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/trunc_http.pbx"
        with pytest.raises(PbxError, match="Truncated PBX file"):
            load_pbx(url)
    finally:
        srv.shutdown()
        srv.server_close()

    # 6. P1-1: embed_anndata(open_PbxReader) & read_pbx(open_PbxReader) succeed without closing caller's reader!
    with PbxReader(p_ok) as r_open:
        d_open = read_pbx(r_open, as_anndata=False, load_counts=False)
        assert d_open["shape"] == (32, C_csr.shape[1])
        if "anndata" in sys.modules or pytest.importorskip("anndata"):
            from meridian.anndata import embed_anndata
            ad_open = embed_anndata(r_open, device="cpu", seed=0, n_epochs=20)
            assert ad_open is not None and ad_open.obsm["X_meridian"].shape == (32, 2)
            assert np.all(np.isfinite(ad_open.obsm["X_meridian"]))
        # Caller's reader must still be open and readable!
        assert r_open.latent().shape == X_lat.shape


def test_pbx_cross_file_latent_refused_and_metadata_edge_cases(tmp_path, monkeypatch):
    """Cross-file .pbx cell/latent projection raises ValueError (incl. after save/load); float cat & meta:null handled cleanly."""
    from meridian.megascale import fit_meridian_megascale, project_atlas

    monkeypatch.setitem(sys.modules, "panbiota_pbx", None)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)

    X_a, C_a, xy_a, cl_a = _make_clustered_data(seed=71, n=48, d_lat=6)
    X_b, C_b, xy_b, cl_b = _make_clustered_data(seed=72, n=48, d_lat=6)
    p_a = _write_synthetic_pbx(tmp_path / "file_a.pbx", C_a, latent=X_a, xy=xy_a, clusters=cl_a)
    p_b = _write_synthetic_pbx(tmp_path / "file_b.pbx", C_b, latent=X_b, xy=xy_b, clusters=cl_b)

    # 1. Same-file .pbx fit -> transform / partial_fit PASSES, cross-file .pbx latent RAISES ValueError!
    m = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(p_a)
    assert isinstance(m._pbx_latent_fingerprint_, str) and len(m._pbx_latent_fingerprint_) == 64
    Y_same = m.transform(p_a)
    assert Y_same.shape == (48, 2) and np.all(np.isfinite(Y_same))
    with pytest.raises(ValueError, match="use_latent=False"):
        m.transform(p_b)
    with pytest.raises(ValueError, match="use_latent=False"):
        m.transform_with_diagnostics(p_b)
    with pytest.raises(ValueError, match="use_latent=False"):
        m.partial_fit(p_b)

    # 2. Fingerprint persists across save() / load()!
    ckpt = tmp_path / "m_pbx_a.pkl"
    m.save(str(ckpt))
    m_reloaded = MERIDIAN.load(str(ckpt))
    assert m_reloaded._pbx_latent_fingerprint_ == m._pbx_latent_fingerprint_
    assert m_reloaded.transform(p_a).shape == (48, 2)
    with pytest.raises(ValueError, match="use_latent=False"):
        m_reloaded.transform(p_b)

    # 3. Non-latent model (fitted on raw NumPy array) also refuses a .pbx latent block!
    m_raw = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(X_a)
    assert m_raw._pbx_latent_fingerprint_ is None
    with pytest.raises(ValueError, match="use_latent=False"):
        m_raw.transform(p_b)

    # 4. Megascale fit_meridian_megascale + project_atlas enforces the exact same guard!
    m_mega = MERIDIAN(device="cpu", seed=0, n_epochs=25)
    fit_meridian_megascale(m_mega, p_a, atlas_size=24)
    assert project_atlas(m_mega, p_a, diagnostics=False)["Y"].shape == (48, 2)
    with pytest.raises(ValueError, match="use_latent=False"):
        project_atlas(m_mega, p_b, diagnostics=False)

    # 5. Non-integer (float32) category dtype raises PbxError, and "meta": null -> {}!
    raw_f = np.array([0.0, 1.0, 0.0, 1.0], dtype="<f4").tobytes()
    pk_f = _deflate_raw(raw_f)
    d_null = {
        "format": "pbx", "version": 1, "meta": None,
        "blocks": [{
            "name": "cell/cluster", "codec": 2, "offset": 0, "size": len(pk_f), "raw": len(raw_f),
            "crc": zlib.crc32(pk_f) & 0xFFFFFFFF, "categories": ["A", "B"],
            "arrays": [{"name": "cluster", "dtype": "f32", "shape": [4], "filter": "none", "at": 0, "bytes": len(raw_f)}],
        }],
    }
    fp_null = tmp_path / "meta_null_float_cat.pbx"
    fp_null.write_bytes(_pack_raw_pbx(4, 4, d_null, pk_f))
    with PbxReader(fp_null) as r_null:
        assert r_null.meta == {}
        with pytest.raises(PbxError, match="integer dtype"):
            r_null.cell_column("cluster")

    # 6. Legacy panbiota_atlas fallback strips meta["tools"]["rheon"] via _clean_meta()!
    import types
    class _FakeLegacyPbx:
        def __init__(self, path):
            self.n_cells, self.n_genes = X_a.shape[0], C_a.shape[1]
            self.meta = {"flow": {"k": 1}, "tools": {"rheon": "0.1", "meridian": "0.29.0"}}
            self.blocks = {}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def latent(self): return X_a

    fake_atlas = types.ModuleType("panbiota_atlas")
    fake_atlas.PbxFile = _FakeLegacyPbx
    monkeypatch.setitem(sys.modules, "panbiota_atlas", fake_atlas)
    _, meta_leg = load_pbx(p_a, return_metadata=True)
    assert "flow" not in meta_leg["meta"]
    assert "rheon" not in meta_leg["meta"].get("tools", {})
    assert meta_leg["meta"]["tools"]["meridian"] == "0.29.0"


def test_pbx_rfc1951_and_nnz_prealloc_dos_rejected(tmp_path, monkeypatch):
    """Hostile deflate-raw >1032x bombs and inflated shard nnz claims raise PbxError before allocating."""
    monkeypatch.setitem(sys.modules, "panbiota_pbx", None)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", None)
    b64_one = base64.b64encode(np.array([1.0], dtype="<f4").tobytes()).decode("ascii")
    pk, rl, crc = _pack_raw_shard([1] * 4, [0] * 4, [0] * 4, width=2)

    # 1. Hostile shard claiming raw > 1032 * size -> PbxError BEFORE decompress/alloc!
    d_bomb = {"format": "pbx", "version": 1, "meta": {}, "blocks": [], "counts": {
        "dictionary": b64_one, "escape": 255,
        "cells": {"codec": 2, "index_width": 2, "start": [0, 4], "offset": [0], "size": [len(pk)], "raw": [1032 * len(pk) + 1], "values": [4], "crc": [crc]},
    }}
    fp_bomb = tmp_path / "shard_bomb.pbx"
    fp_bomb.write_bytes(_pack_raw_pbx(4, 4, d_bomb, pk))
    with pytest.raises(PbxError, match="RFC-1951"):
        load_pbx(fp_bomb)

    # 2. Hostile shard claiming 500_000_000 nnz inside a tiny raw buffer -> PbxError BEFORE np.empty(total_nnz)!
    d_nnz = {"format": "pbx", "version": 1, "meta": {}, "blocks": [], "counts": {
        "dictionary": b64_one, "escape": 255,
        "cells": {"codec": 2, "index_width": 2, "start": [0, 4], "offset": [0], "size": [len(pk)], "raw": [rl], "values": [500_000_000], "crc": [crc]},
    }}
    fp_nnz = tmp_path / "shard_nnz_dos.pbx"
    fp_nnz.write_bytes(_pack_raw_pbx(4, 4, d_nnz, pk))
    with pytest.raises(PbxError, match="exceeds raw shard size"):
        load_pbx(fp_nnz)

    # 3. Hostile block claiming raw > 1032 * size -> PbxError BEFORE decompress!
    raw_b = np.zeros(4, dtype=np.uint8).tobytes()
    pk_b = _deflate_raw(raw_b)
    d_blk = {"format": "pbx", "version": 1, "meta": {}, "blocks": [{
        "name": "cell/cluster", "codec": 2, "offset": 0, "size": len(pk_b),
        "raw": 1032 * len(pk_b) + 1, "crc": zlib.crc32(pk_b) & 0xFFFFFFFF,
        "arrays": [{"name": "cluster", "dtype": "u8", "shape": [4], "filter": "none", "at": 0, "bytes": 4}],
    }]}
    fp_blk = tmp_path / "blk_bomb.pbx"
    fp_blk.write_bytes(_pack_raw_pbx(4, 4, d_blk, pk_b))
    with PbxReader(fp_blk) as r:
        with pytest.raises(PbxError, match="RFC-1951"):
            r.cell_column("cluster")

    # 4. Hostile header claiming dir_raw > 1032 * dir_length -> PbxError on open!
    dir_raw = json.dumps({"format": "pbx", "version": 1, "meta": {}, "blocks": []}).encode("utf-8")
    dir_pk = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_pk) & 0xFFFFFFFF
    data_off = (HEADER_LENGTH + len(dir_pk) + 7) & ~7
    hdr_body = struct.pack(
        "<8sHHIQIIIIIIQI", MAGIC, 1, HEADER_LENGTH, 0, 4, 4,
        HEADER_LENGTH, len(dir_pk), 1032 * len(dir_pk) + 1, dir_crc,
        data_off, data_off, data_off,
    )
    hdr = HEADER.pack(
        MAGIC, 1, HEADER_LENGTH, 0, 4, 4,
        HEADER_LENGTH, len(dir_pk), 1032 * len(dir_pk) + 1, dir_crc,
        data_off, data_off, data_off, zlib.crc32(hdr_body) & 0xFFFFFFFF,
    )
    fp_dir = tmp_path / "dir_bomb.pbx"
    fp_dir.write_bytes(hdr + dir_pk + b"\x00" * (data_off - HEADER_LENGTH - len(dir_pk)))
    with pytest.raises(PbxError, match="RFC-1951"):
        PbxReader(fp_dir)
