"""CUDA units for the embedding optimizer and placement kernels.

Compile before retaining a context on this thread. Array sizes enter
as arguments, not source. Build the warp-sized storage tiles
for the rank and placement kernels up to the search block limit.
"""

from functools import lru_cache

from .order import _ORDER, _SCAN
from .products import _MATH
from .element import _ELEMENT
from .reduce import _REDUCE
from .krylov import _KRY
from .rows import _ROWS
from .index import _INDEX
from .sampling import _DRAWS
from .select import _LOOKUP


def startup_units():
    from .. import _opt_cuda as opt
    from .. import _cuda, _charts_cuda, _graph_cuda

    for src in (
        _ORDER,
        _SCAN,
        _MATH,
        _ROWS,
        _ELEMENT,
        _REDUCE,
        _KRY,
        _INDEX,
        _DRAWS,
        _LOOKUP,
        _cuda._SELECT,
        _graph_cuda._SEARCH,
    ):
        yield src, False
    yield _charts_cuda._SOURCE, True
    for src in (
        opt._EXACT_CAUCHY_2D_SRC,
        opt._CSR_ATT_2D_SRC,
        opt._CSR_ATT_3D_SRC,
        opt._CIC_SCATTER_3D_SRC,
        opt._CIC_GATHER_3D_SRC,
        opt._LMC_STATS_3D_SRC,
        opt._LMC_GRAD_BAL_3D_SRC,
        opt._JACOBS_STEP_SRC,
        opt._BARY_MOM_SRC,
        opt._POP_GRAD_COL_SRC,
        opt._BARY_REDUCE_SRC,
        opt._BARY_SPREAD_SRC,
        opt._CIC_SCATTER_2D_SRC,
        opt._CIC_GATHER_2D_Z_SRC,
        opt._RFFT_SPEC_2D_SRC,
        opt._BARY_VAR_SRC,
        opt._LMC_STATS_2D_COL_SRC,
        opt._LMC_GRAD_BAL_2D_COL_SRC,
        opt._PATCH_GRAD_2D_SRC,
        opt._CIC_GATHER_2D_SRC,
        opt._LMC_STATS_2D_SRC,
        opt._LMC_GRAD_BAL_2D_SRC,
    ):
        yield src, True
    from .. import _allrows, _moves, _calibrate_cuda, _edge_storage, _far_links
    from .. import _affine, _stream, _patch_reduce, _repulsion_cuda, _target_builder, _targets_cuda
    from .. import _screen as near, _tickets as far
    from . import direct, epochs, motion, queries

    for src in (
        epochs._CONTROL,
        motion._GROUPS,
        queries._QUERY,
        _repulsion_cuda._BOUNDARY,
        _repulsion_cuda._WEIGHTS,
        _affine._READ,
        _moves._SRC,
        _calibrate_cuda._SRC,
        _target_builder._SRC,
        near._RANK,
        _stream._BACK,
        _stream._READ,
    ):
        yield src, False
    for src in (
        direct._SRC,
        _edge_storage._PACK,
        _far_links._SRC,
        _repulsion_cuda._SRC,
        _allrows._SRC,
        _graph_cuda._SRC,
        _targets_cuda._SRC,
    ):
        yield src, True
    from .. import _order, _ranks, _relax, _place, _arrays

    yield _relax._SRC, True
    # An update ends on the ranks up to 4k. The full rank ladder on the
    # largest supported neighbourhood bounds the point and column arrays.
    largest = _arrays.SEARCH_WIDTH // 4
    n = _ranks.edge(4 * largest)[1] + 2
    _, cols, _ = _ranks.ladder(n, largest, 4 * largest)
    for width in range(_cuda.WARP, _cuda.capacity(len(cols)) + 1, _cuda.WARP):
        yield _ranks.source((), range(width)), False
    for width in sorted({_order.width(k) for k in range(1, largest + 1)}):
        yield _order.source(width), True
    for k in range(_cuda.WARP, _cuda.capacity(largest) + 1, _cuda.WARP):
        for src in _place.kernel_sources(n, k):
            yield src, False
    split = _targets_cuda._CHANGES.replace("COUNT_OFFERS", str(_moves._TRIES))
    yield split, True
    for slot in ("int", "long long"):
        yield (
            _patch_reduce._SRC.replace("BLOCK_SIZE", str(_patch_reduce._BATCH)).replace(
                "SLOT_TYPE", slot
            ),
            False,
        )
    yield near._DISTANCE, False
    yield far._SCALAR, False
    yield far._SCAN, False
    for chunks in range(2, near._CACHE_BLOCKS + 2, 2):
        yield near._screen_source(chunks), False
    for k in (32, 64, 128, 256):
        yield near._merge_source(k), False
    for s in (8, 16, 32):
        yield far._pick_source(s), False


def units():
    """Complete wheel image, including less common map and query shapes.

    Keep the chart specializations off the startup path. On a source install
    these are compiled only when needed. On a wheel the same lookup loads
    the matching image; the CUDA compiler need not even be installed.
    """
    yield from startup_units()
    from .. import _opt_cuda, _charts_cuda, _place, _cuda, _far_links, _arrays

    yield _opt_cuda._CSR_ATT_CAUCHY_P3M_3D_SRC, True
    yield _far_links._SRC, False
    yield _charts_cuda._SOURCE_3D, True
    for dim in _charts_cuda.ND_WIDTHS:
        yield _charts_cuda.nd_source(dim), True
    last = _cuda.capacity(_arrays.SEARCH_WIDTH // 4)
    for width in range(_cuda.WARP, last + 1, _cuda.WARP):
        for src in _place.kernel_sources(width, width, 3):
            yield src, False
    yield _place._source(b"climb", last + 1, 2), False


@lru_cache(None)
def complete(arch):
    """Check the archive directory once, without loading the GPU images."""
    from pathlib import Path
    from zipfile import ZipFile

    path = Path(__file__).with_name(f"sm_{int(arch)}.zip")
    if not path.is_file():
        return False
    with ZipFile(path) as archive:
        names = set(archive.namelist())
    return all(binary_name(arch, unit) in names for unit in units())


def binary_name(arch, entry):
    """The same source compiled for different targets or math modes is different code."""
    from hashlib import sha256
    from .driver import options

    source, fast = entry
    return sha256(b"\0".join((*options(arch, fast), source.encode()))).hexdigest()


def installed(arch, required):
    """Read only the wheel's own immutable CUDA images. Editable installs
    and other architectures can compile the same units from source."""
    from pathlib import Path

    path = Path(__file__).with_name(f"sm_{int(arch)}.zip")
    if not path.is_file():
        return {}
    from zipfile import ZipFile
    import numpy as np

    with ZipFile(path) as archive:
        keys = {binary_name(arch, k): k for k in required}
        stored = set(archive.namelist())
        return {
            entry: np.frombuffer(archive.read(name), dtype=np.uint8)
            for name, entry in keys.items() if name in stored
        }
