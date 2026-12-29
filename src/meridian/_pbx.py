"""Zero-dependency reader and loader for PBX v1 (.pbx) single-cell files.

Implements the PBX1 v1 binary specification using only Python's standard library
(``zlib``, ``struct``, ``json``, ``base64``, ``hashlib``, ``tempfile``,
``urllib.request``) plus ``numpy`` (with optional ``scipy.sparse``, ``anndata``/
``pandas``, ``zstandard``/``compression.zstd``, or ``panbiota_atlas`` when
installed).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import tempfile
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "pseudotime",
    "cell/flow", "flow",
    "cell/branch", "branch",
    "cell/fates", "fates",
    "cell/fate_entropy", "fate_entropy",
    "cell/cyclic_phase", "cyclic_phase",
    "cell/growth_rate", "growth_rate",
})
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_MAX_I32 = (1 << 31) - 1
_DEFLATE_MAX_RATIO = 1032  # Exact RFC-1951 theoretical maximum deflate compression ratio (258 B / 2 bits).


def _clean_meta(raw_meta: Any) -> dict[str, Any]:
    if not isinstance(raw_meta, dict):
        return {}
    out = dict(raw_meta)
    if isinstance(out.get("flow"), dict):
        out.pop("flow", None)
    if isinstance(out.get("tools"), dict) and "rheon" in out["tools"]:
        tools = dict(out["tools"])
        tools.pop("rheon", None)
        out["tools"] = tools
    return out


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``.pbx`` path, HTTP(S) URL, ``PbxReader``, or PBX1 file."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _check_unpacked_bound(codec: int, packed_size: int, raw_size: int, label: str = "block") -> None:
    if packed_size < 0 or raw_size < 0:
        raise PbxError(f"Negative {label} size (packed={packed_size}, raw={raw_size})")
    if codec == CODEC_NONE and raw_size != packed_size:
        raise PbxError(f"Uncompressed {label} length mismatch (packed={packed_size} != raw={raw_size})")
    if codec == CODEC_DEFLATE and (
        (packed_size == 0 and raw_size > 0) or raw_size > _DEFLATE_MAX_RATIO * packed_size
    ):
        raise PbxError(
            f"Declared deflate-raw {label} size {raw_size} exceeds RFC-1951 bound "
            f"{_DEFLATE_MAX_RATIO} * {packed_size}"
        )


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    _check_unpacked_bound(codec, len(data), raw_size, "block")
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        try:
            out = zlib.decompress(data, -15, raw_size or 1)
        except zlib.error as exc:
            raise PbxError(f"Corrupt deflate-raw block: {exc}") from exc
    elif codec == CODEC_ZSTD:
        try:
            from compression import zstd as _py_zstd
        except ImportError:
            _py_zstd = None
        if _py_zstd is not None:
            try:
                out = _py_zstd.decompress(data)
            except Exception as exc:
                raise PbxError(f"Corrupt zstd block: {exc}") from exc
        else:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            try:
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
            except Exception as exc:
                raise PbxError(f"Corrupt zstd block: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: array slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        if n < 0:
            raise PbxError(f"{spec['name']}: negative string count {n}")
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"{spec['name']}: invalid UTF-8 string block: {exc}") from exc
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    dtype_key = spec.get("dtype")
    if dtype_key not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {dtype_key!r}")
    dt = np.dtype(DTYPES[dtype_key])
    shape = [int(d) for d in spec["shape"]]
    if any(d < 0 for d in shape):
        raise PbxError(f"{spec.get('name', '?')}: negative array shape {shape}")
    expected = math.prod(shape) * dt.itemsize if shape else dt.itemsize
    if size != expected:
        raise PbxError(f"{spec.get('name', '?')}: byte length {size} != expected {expected} for shape {shape}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated shard payload: need at least {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.int64)) != nnz:
        raise PbxError(f"Shard row sizes sum to {int(sizes.sum(dtype=np.int64))}, expected nnz={nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"Shard escape tail {rem} bytes != expected {4 * n_esc} bytes for {n_esc} escapes")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")
        self.size: int | None = os.fstat(self._fh.fileno()).st_size

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Negative read bounds: offset={offset}, length={length}")
        self._fh.seek(offset)
        return self._fh.read(length)

    def sha256(self) -> str:
        h = hashlib.sha256()
        with open(self.path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    """HTTP(S) Range reader with clean temporary-file fallback for non-Range servers."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._tmp_path: str | None = None
        self._tmp_fh: Any = None
        self._sha256: str | None = None
        self.size: int | None = None

    def _download_to_temp(self, resp: Any) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="meridian_pbx_")
        self._tmp_path = os.path.join(self._tmp_dir.name, "input.pbx")
        h = hashlib.sha256()
        with open(self._tmp_path, "wb") as out:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                h.update(chunk)
                out.write(chunk)
        self._sha256 = h.hexdigest()
        self._tmp_fh = open(self._tmp_path, "rb")
        self.size = os.fstat(self._tmp_fh.fileno()).st_size

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self._tmp_fh is not None:
            self._tmp_fh.seek(offset)
            return self._tmp_fh.read(length)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 206:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    tot = cr.rsplit("/", 1)[1].strip()
                    if tot.isdigit():
                        self.size = int(tot)
                return resp.read()
            # Server ignored Range header (200 OK): stream cleanly into $TMPDIR temp file once.
            self._download_to_temp(resp)
        self._tmp_fh.seek(offset)
        return self._tmp_fh.read(length)

    def sha256(self) -> str:
        if self._sha256 is not None:
            return self._sha256
        h = hashlib.sha256()
        with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                h.update(chunk)
        self._sha256 = h.hexdigest()
        return self._sha256

    def close(self) -> None:
        if self._tmp_fh is not None and not self._tmp_fh.closed:
            self._tmp_fh.close()
        self._tmp_fh = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
            self._tmp_path = None


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source: _FileSource | _HttpRangeSource = (
            _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        )
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, hdr_len, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if hdr_len != HEADER_LENGTH:
                raise PbxError(f"Unsupported PBX header length {hdr_len} (expected {HEADER_LENGTH})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self.n_cells < 0 or self.n_genes < 0 or self.n_cells > _MAX_I32 or self.n_genes > _MAX_I32:
                raise PbxError(f"PBX matrix shape out of supported int32 range: ({self.n_cells}, {self.n_genes})")
            if self.file_length < HEADER_LENGTH or self.data_offset < HEADER_LENGTH or self.data_offset > self.file_length:
                raise PbxError(f"Invalid PBX offsets: data_offset={self.data_offset}, file_length={self.file_length}")
            if self._source.size is not None and self._source.size < self.file_length:
                raise PbxError(f"Truncated PBX file: actual {self._source.size} bytes < header file_length {self.file_length}")
            _check_unpacked_bound(CODEC_DEFLATE, dir_length, dir_raw, "directory")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PbxError(f"Malformed PBX directory JSON: {exc}") from exc
            if not isinstance(self.directory, dict):
                raise PbxError("PBX directory must be a JSON object")
            self.meta: dict[str, Any] = _clean_meta(self.directory.get("meta", {}))
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"] not in _HELD_BACK_BLOCKS
                and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                try:
                    raw_dict = base64.b64decode(c["dictionary"], validate=True)
                except Exception as exc:
                    raise PbxError(f"Malformed PBX count dictionary base64: {exc}") from exc
                if len(raw_dict) % 4 != 0 or len(raw_dict) // 4 > 255:
                    raise PbxError(f"Invalid PBX count dictionary length {len(raw_dict)} bytes")
                d = np.frombuffer(raw_dict, "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def file_sha256(self) -> str:
        return self._source.sha256()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(f"PBX read [{offset}:{offset + size}] out of bounds for file_length={self.file_length}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _fetch_data(self, rel_offset: int, size: int) -> bytes:
        if rel_offset < 0 or size < 0:
            raise PbxError(f"PBX data block [{rel_offset}:{rel_offset + size}] out of bounds")
        return self._fetch(self.data_offset + rel_offset, size)

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        _check_unpacked_bound(int(b["codec"]), int(b["size"]), int(b["raw"]), f"block {name!r}")
        packed = self._fetch_data(int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    @staticmethod
    def _validate_cat_codes(arr: np.ndarray, cats: list[Any], name: str) -> None:
        if not np.issubdtype(arr.dtype, np.integer):
            raise PbxError(f"{name}: category codes must have integer dtype, got {arr.dtype}")
        if arr.size == 0:
            return
        if not cats:
            raise PbxError(f"{name}: non-empty category codes with empty categories list")
        if int(arr.min()) < 0 or int(arr.max()) >= len(cats):
            raise PbxError(f"{name}: category code out of bounds [0, {len(cats) - 1}]")

    @staticmethod
    def _validate_shard_table(t: Any, expected_rows: int, label: str) -> tuple[list[int], int]:
        if not isinstance(t, dict) or "start" not in t:
            raise PbxError(f"Malformed {label} table: missing 'start'")
        starts = t["start"]
        if not isinstance(starts, list) or len(starts) < 1:
            raise PbxError(f"Malformed {label} starts table")
        if int(starts[0]) != 0 or int(starts[-1]) != expected_rows:
            raise PbxError(f"Malformed {label} starts table: expected 0..{expected_rows}, got {starts[0]}..{starts[-1]}")
        n_chunks = len(starts) - 1
        if expected_rows > 0 and n_chunks < 1:
            raise PbxError(f"Malformed {label} starts table: no chunks for {expected_rows} rows")
        width = int(t.get("index_width", 0))
        if width not in (2, 4):
            raise PbxError(f"Unsupported {label} index_width {width}")
        codec = int(t.get("codec", -1))
        for key in ("offset", "size", "raw", "values", "crc"):
            col = t.get(key)
            if not isinstance(col, list) or len(col) != n_chunks:
                raise PbxError(f"Malformed {label} table: '{key}' length != {n_chunks}")
        total_nnz = 0
        for i in range(n_chunks):
            a, b = int(starts[i]), int(starts[i + 1])
            if a < 0 or b < a or b > expected_rows:
                raise PbxError(f"Non-monotonic or out-of-bounds {label} chunk {i}: {a}..{b}")
            sz_i, raw_i, nv = int(t["size"][i]), int(t["raw"][i]), int(t["values"][i])
            _check_unpacked_bound(codec, sz_i, raw_i, f"{label} chunk {i}")
            if nv < 0:
                raise PbxError(f"Negative nnz {nv} in {label} chunk {i}")
            if (b - a) * 4 + nv * (width + 1) > raw_i:
                raise PbxError(
                    f"Declared nnz {nv} in {label} chunk {i} exceeds raw shard size {raw_i} "
                    f"(minimum {(b - a) * 4 + nv * (width + 1)} bytes)"
                )
            total_nnz += nv
        return [int(s) for s in starts], total_nnz

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = b["categories"]
            self._validate_cat_codes(arr, cats, b["name"])
            return np.asarray(cats, dtype=object)[arr]
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(row_start, row_end, indptr, indices, data)`` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts, _ = self._validate_shard_table(t, self.n_cells, "cell-chunk")
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch_data(int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            if idx.size and (int(idx.max()) >= self.n_genes or int(idx.max()) > _MAX_I32):
                raise PbxError(f"Out-of-bounds gene index {int(idx.max())} in cell chunk {i} (n_genes={self.n_genes})")
            indptr = np.zeros(b - a + 1, dtype=np.int64)
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full ``(n_cells, n_genes)`` float32 ``scipy.sparse.csr_matrix``."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _, total_nnz = self._validate_shard_table(t_cells, self.n_cells, "cell-chunk")
            indptr = np.zeros(self.n_cells + 1, dtype=np.int64)
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                if pos + nnz > total_nnz:
                    raise PbxError(f"Cell chunk nnz overflow: {pos + nnz} > {total_nnz}")
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            if pos != total_nnz or int(indptr[-1]) != total_nnz:
                raise PbxError(f"Cell chunk nnz mismatch: unpacked {pos} != declared {total_nnz}")
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c.get("genes")
        if t_genes is None:
            raise PbxError("PBX counts table missing 'genes' deflate-raw fallback shards")
        starts, total_nnz = self._validate_shard_table(t_genes, self.n_genes, "gene-shard")
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        g_indptr = np.zeros(self.n_genes + 1, dtype=np.int64)
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch_data(int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut)
            if idx.size and (int(idx.max()) >= self.n_cells or int(idx.max()) > _MAX_I32):
                raise PbxError(f"Out-of-bounds cell index {int(idx.max())} in gene shard {i} (n_cells={self.n_cells})")
            nnz = vals.size
            if pos + nnz > total_nnz:
                raise PbxError(f"Gene shard nnz overflow: {pos + nnz} > {total_nnz}")
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        if pos != total_nnz or int(g_indptr[-1]) != total_nnz:
            raise PbxError(f"Gene shard nnz mismatch: unpacked {pos} != declared {total_nnz}")
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return a plain dict ``{X, obs, var, obsm, uns}`` usable without ``anndata`` or ``pandas``."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                self._validate_cat_codes(arr, b["categories"], b["name"])
                obs[col] = np.asarray(b["categories"], dtype=object)[arr]
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            if cats is not None:
                self._validate_cat_codes(svg["category"], cats, "gene/svg")
                var["svg_category"] = np.asarray(cats, dtype=object)[svg["category"]]
            else:
                var["svg_category"] = svg["category"]
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an ``anndata.AnnData``."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                self._validate_cat_codes(arr, b["categories"], b["name"])
                obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr() if load_counts else None
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            if cats is not None:
                self._validate_cat_codes(svg["category"], cats, "gene/svg")
                a.var["svg_category"] = pd.Categorical.from_codes(svg["category"], cats)
            else:
                a.var["svg_category"] = pd.Categorical(svg["category"])
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def _local_sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _try_panbiota_load(
    source: str | os.PathLike[str],
    *,
    use_latent: bool,
    return_metadata: bool,
) -> Any | None:
    """Delegate to optional ``panbiota_pbx.open_pbx`` or ``panbiota_atlas.PbxFile`` when installed."""
    if isinstance(source, PbxReader):
        return None
    s = os.fspath(source)

    # 1. Prefer canonical frozen v1 package `panbiota_pbx` when installed (supports local, https://, gs://).
    try:
        import panbiota_pbx
    except ImportError:
        panbiota_pbx = None
    open_fn = getattr(panbiota_pbx, "open_pbx", None) if panbiota_pbx is not None else None
    if open_fn is not None:
        pf = open_fn(s)
        try:
            obsm = getattr(pf, "obsm", {})
            lat = obsm["X_latent"] if (use_latent and "X_latent" in obsm) else None
            if lat is not None and np.asarray(lat).size > 0:
                X = np.ascontiguousarray(lat, dtype=np.float32)
                feat_src = "latent"
            else:
                X = pf.to_csr()
                feat_src = "counts"
            if not return_metadata:
                return X
            obs = getattr(pf, "obs", {})
            clean_meta = _clean_meta(getattr(pf, "meta", {}))
            meta = {
                "source": s,
                "feature_source": feat_src,
                "n_cells": int(getattr(pf, "n_cells", X.shape[0])),
                "n_genes": int(getattr(pf, "n_genes", X.shape[1])),
                "meta": clean_meta,
                "sha256": _local_sha256(s),
                "xy": obsm["X_meridian"] if "X_meridian" in obsm else (obsm["X_xy"] if "X_xy" in obsm else None),
                "spatial": obsm["spatial"] if "spatial" in obsm else None,
                "cluster": obs["cluster"] if "cluster" in obs else None,
            }
            return X, meta
        finally:
            if hasattr(pf, "close"):
                pf.close()

    # 2. Fallback to optional `panbiota_atlas.PbxFile` for local paths when installed.
    if s.lower().startswith(("http://", "https://", "gs://")):
        return None
    try:
        import panbiota_atlas
    except ImportError:
        return None
    pbx_cls = getattr(panbiota_atlas, "PbxFile", None)
    if pbx_cls is None:
        return None
    with pbx_cls(s) as pf:
        lat = pf.latent() if (use_latent and hasattr(pf, "latent")) else None
        if lat is not None and np.asarray(lat).size > 0:
            X = np.ascontiguousarray(lat, dtype=np.float32)
            feat_src = "latent"
        else:
            X = pf.read_counts_csr() if hasattr(pf, "read_counts_csr") else pf.counts()
            feat_src = "counts"
        if not return_metadata:
            return X
        clean_meta = _clean_meta(getattr(pf, "meta", {}))
        meta = {
            "source": s,
            "feature_source": feat_src,
            "n_cells": int(getattr(pf, "n_cells", X.shape[0])),
            "n_genes": int(getattr(pf, "n_genes", X.shape[1])),
            "meta": clean_meta,
            "sha256": _local_sha256(s),
            "xy": pf.xy() if hasattr(pf, "xy") else None,
            "spatial": pf.spatial() if hasattr(pf, "spatial") else None,
            "cluster": pf.cell_column("cluster") if hasattr(pf, "cell_column") and "cell/cluster" in getattr(pf, "blocks", {}) else None,
        }
        return X, meta


def load_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    use_latent: bool = True,
    return_metadata: bool = False,
) -> Any:
    """Load a feature matrix from a ``.pbx`` file path, HTTP(S) URL, or ``PbxReader``.

    Reads the ``latent`` block (``float32`` dense array) when present and
    ``use_latent=True``; otherwise extracts the ``counts`` matrix as a
    ``float32`` ``scipy.sparse.csr_matrix``.
    """
    delegated = _try_panbiota_load(source, use_latent=use_latent, return_metadata=return_metadata)
    if delegated is not None:
        return delegated

    owns = not isinstance(source, PbxReader)
    reader = PbxReader(source) if owns else source
    try:
        lat = reader.latent() if use_latent else None
        if lat is not None and lat.size > 0:
            X: Any = np.ascontiguousarray(lat, dtype=np.float32)
            feat_src = "latent"
        else:
            X = reader.read_counts_csr()
            feat_src = "counts"
        if not return_metadata:
            return X
        meta = {
            "source": reader.path,
            "feature_source": feat_src,
            "n_cells": reader.n_cells,
            "n_genes": reader.n_genes,
            "meta": dict(reader.meta),
            "sha256": reader.file_sha256(),
            "xy": reader.xy(),
            "spatial": reader.spatial(),
            "cluster": reader.cell_column("cluster") if "cell/cluster" in reader.blocks else None,
        }
        return X, meta
    finally:
        if owns:
            reader.close()


def _try_panbiota_anndata(source: str | os.PathLike[str], *, load_counts: bool = True) -> Any | None:
    s = os.fspath(source)
    try:
        import panbiota_pbx
    except ImportError:
        panbiota_pbx = None
    open_fn = getattr(panbiota_pbx, "open_pbx", None) if panbiota_pbx is not None else None
    if open_fn is not None:
        pf = open_fn(s)
        try:
            a = pf.to_anndata()
            if isinstance(a.uns.get("pbx"), dict):
                a.uns["pbx"] = _clean_meta(a.uns["pbx"])
            return a
        finally:
            if hasattr(pf, "close"):
                pf.close()
    if not s.lower().startswith(("http://", "https://", "gs://")):
        try:
            import panbiota_atlas
        except ImportError:
            panbiota_atlas = None
        pbx_cls = getattr(panbiota_atlas, "PbxFile", None) if panbiota_atlas is not None else None
        if pbx_cls is not None:
            with pbx_cls(s) as pf:
                a = pf.to_anndata(load_counts=load_counts)
                if isinstance(a.uns.get("pbx"), dict):
                    a.uns["pbx"] = _clean_meta(a.uns["pbx"])
                return a
    return None


def _latent_fingerprint(X: np.ndarray, n_cells: int, n_genes: int) -> str:
    arr = np.ascontiguousarray(X, dtype=np.float32)
    h = hashlib.sha256()
    h.update(f"pbx-latent:{int(n_cells)}:{int(n_genes)}:{tuple(int(s) for s in arr.shape)}:".encode("ascii"))
    h.update(memoryview(arr).cast("B") if arr.size > 0 else b"")
    return h.hexdigest()


def load_pbx_with_provenance(
    source: str | os.PathLike[str] | PbxReader,
    *,
    use_latent: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a ``.pbx`` feature matrix alongside lightweight provenance and latent fingerprint."""
    X, meta = load_pbx(source, use_latent=use_latent, return_metadata=True)
    feat_src = meta.get("feature_source", "counts")
    latent_fp = (
        _latent_fingerprint(X, int(meta.get("n_cells", X.shape[0])), int(meta.get("n_genes", X.shape[1])))
        if feat_src == "latent"
        else None
    )
    prov = {
        "feature_source": feat_src,
        "latent_fingerprint": latent_fp,
        "n_cells": int(meta.get("n_cells", X.shape[0])),
        "n_genes": int(meta.get("n_genes", X.shape[1])),
        "sha256": meta.get("sha256"),
    }
    return X, prov


def check_pbx_latent_compatibility(model: Any, query_latent_fp: str | None, *, op: str = "transform") -> None:
    """Refuse projecting an unaligned cross-file ``.pbx`` ``cell/latent`` block onto a fitted model."""
    if query_latent_fp is None:
        return
    ref_fp = getattr(model, "_pbx_latent_fingerprint_", None)
    if ref_fp is None:
        raise ValueError(
            f"Cannot {op}() a .pbx file's per-file cell/latent block onto a model that was not fitted on "
            "that same .pbx file's cell/latent space: .pbx latent embeddings are fitted independently per "
            "file and are not aligned across datasets. Call load_pbx(path, use_latent=False), align raw "
            "counts on shared gene_names, and project into a shared feature space before fitting/transforming."
        )
    if ref_fp != query_latent_fp:
        raise ValueError(
            f"Cannot {op}() a different .pbx file's per-file cell/latent block onto a model fitted on "
            "another .pbx file's cell/latent space: .pbx latent embeddings are fitted independently per "
            "file and are not aligned across files. Call load_pbx(path, use_latent=False), align raw "
            "counts on shared gene_names, and project both files into a shared representation instead."
        )


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = False,
    load_counts: bool = True,
) -> Any:
    """Open a ``.pbx`` file, URL, or ``PbxReader`` and return an ``AnnData`` or plain dict."""
    if isinstance(source, PbxReader):
        return source.to_anndata(load_counts=load_counts) if as_anndata else source.to_dict(load_counts=load_counts)
    if as_anndata:
        delegated = _try_panbiota_anndata(source, load_counts=load_counts)
        if delegated is not None:
            return delegated
    with PbxReader(source) as r:
        return r.to_anndata(load_counts=load_counts) if as_anndata else r.to_dict(load_counts=load_counts)
