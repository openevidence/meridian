"""MERIDIAN: Multi-Scale Particle-Mesh Manifold Embedding."""
from .meridian import MERIDIAN
from .geodesic import compute_developable_macro_metric
from .ood import fit_ood_state, score_ood, place_queries_with_diagnostics
from .anndata import embed_anndata

__all__ = [
    "MERIDIAN",
    "embed_anndata",
    "compute_developable_macro_metric",
    "fit_ood_state",
    "score_ood",
    "place_queries_with_diagnostics",
]
__version__ = "0.21.0"
