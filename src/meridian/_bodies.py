"""Which patches hang together, and what follows from it: how many rows a body has, and how much room its rows take in the plane."""
from __future__ import annotations

from . import _arrays as xp


def links_between(between: xp.Tensor, N: int) -> xp.Tensor:
    """The links between the patches, and within them, counted in rows: those of all patches make N. between: sums of the affinities between the patches."""
    from ._host.ops import det_sum
    S = between.double()
    S = S + S.T
    return (S * (N / det_sum(S))).contiguous()


def hang_together(links: xp.Tensor, mass: xp.Tensor) -> xp.Tensor:
    """How much the patches hang together: W_ab, how often a walk along the links that starts in patch a ends in patch b.

    There and back, as many steps each way as there are patches, on the average. So it spreads over all that is well linked, each patch by its rows, and hardly gets to what is linked by less than one part in that
    number. No patch belongs to one body alone, and nothing is cut. links: see `links_between`; mass: the rows of every patch.
    """
    from ._host.ops import det_solve, det_sum, mm_bt
    share = mass.double().clamp_min(1e-6)
    share = share / det_sum(share)
    J, P = links / det_sum(links), xp.diag(share)
    steps = 1.0 / det_sum(share.square())
    way = det_solve(P + steps * (xp.diag(J.sum(1)) - J), P)
    W = mm_bt(way, way.T.contiguous()).clamp_min(0.0)
    return (W / W.sum(1, keepdim=True)).contiguous()


def typical_body(together: xp.Tensor, mass: xp.Tensor, patch: xp.Tensor) -> float:
    """Number of rows in the body of the median row. If a body takes a share s of the rows, a walk that ends anywhere in it comes back to a patch 1 / s times as often as by chance."""
    return float((mass.double() / together.diagonal()).float()[patch.long()].median())


def planar_area(apart: xp.Tensor, together: xp.Tensor) -> xp.Tensor:
    """ln of the area that a row of every patch takes if the body around the patch lies in the plane as a cloud with the main axes that it has in the data.

    In the plane of two main axes a normal cloud thins out as exp(-r^2 / 2), r the distance from its middle in units of its spread along both: ln area = r^2 / 2. This is the mean over all pairs of axes, each counted by
    the product of its two variances, which is how much of the body such a plane shows. It needs no axes, only the distances between the patches: with their products K_ac about the middle of the body and its weights w,

        ln area_a = (S K_aa - sum_c w_c K_ac^2) / (S^2 - sum_ac w_a w_c K_ac^2),   S = sum_a w_a K_aa.

    But few data are normal far out, and a single row far from all others would take any room. In the plane a share exp(-r^2 / 2) of a normal cloud is farther out than r. So no patch gets more room than its place in the
    body gives it: ln area <= -ln(share of the body that is farther out).

    apart: distances between the patches, sheets along themselves; together: the weights of a body around every patch (see `hang_together`).
    """
    from ._host.ops import mm_bt
    D, w = apart.double().square().contiguous(), together
    U = mm_bt(w, D)                                                                       # of body b, a row each: the mean squared distance to patch a
    K = (U - 0.5 * (w * U).sum(1, keepdim=True)).contiguous()
    S = (w * K).sum(1, keepdim=True)
    C = 0.25 * (K.square() + 2.0 * S * K + (w * K.square()).sum(1, keepdim=True) + mm_bt(w, D.square().contiguous()) - 2.0 * U * K - 2.0 * mm_bt((w * K).contiguous(), D))
    rest = S.square() - (w * C).sum(1, keepdim=True)
    flat = rest <= 1e-9 * S.square()                                                      # all along one line
    area = xp.where(flat, 0.5 * K / S.clamp_min(1e-300), (S * K - C) / xp.where(flat, xp.ones_like(rest), rest))
    own = area.diagonal()
    out = (w * (area > own[:, None])).sum(1) + 0.5 * (w * (area == own[:, None])).sum(1)
    return xp.minimum(own, -out.log())
