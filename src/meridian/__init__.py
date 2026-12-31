"""MERIDIAN: Multi-Scale Particle-Mesh Manifold Embedding."""
from .meridian import MERIDIAN
from .geodesic import compute_developable_macro_metric
from .ood import fit_ood_state, score_ood, place_queries_with_diagnostics
from .anndata import embed_anndata
from ._pbx import load_pbx
from ._conformal import benjamini_hochberg, conformal_novelty_pvalues

__all__ = [
    "MERIDIAN",
    "embed_anndata",
    "load_pbx",
    "compute_developable_macro_metric",
    "fit_ood_state",
    "score_ood",
    "place_queries_with_diagnostics",
    "conformal_novelty_pvalues",
    "benjamini_hochberg",
]
__version__ = "0.32.0"
