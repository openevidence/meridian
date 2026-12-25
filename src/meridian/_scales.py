"""The scales that the kernel of a map has passed (2-D maps).

A map unfolds from coarse to fine: its kernel first holds many rows and then ever fewer. Each scale is arranged while the
kernel is about as wide as that scale, and afterwards nothing in the KL divergence of the neighbours holds it: links to
neighbours are short, and a gap wider than the kernel costs them next to nothing. Coarse order is lost again, and groups crack.

Every level of far links is therefore kept as a scale of its own, by the KL divergence between its links and the
similarities of the map under a Cauchy kernel that holds as many rows as they reach.
"""
from __future__ import annotations

import torch


class CoarseScales:
    """The weighted sum, over the levels of `links` (a FarLinks with at least one), of their KL divergences.

    push: a CauchyRepulsion2D, whose arrays over the rows are used. Every level has a mesh of its own: the wider the kernel, the smaller it is."""

    def __init__(self, links, push, grid_size: int | None = None):
        self.links, self.now = links, []
        self.pushes = [type(push)(push.N, push.dev, grid_size, share=push) for _ in range(links.levels)]

    @torch.no_grad()
    def __call__(self, Y: torch.Tensor, count: float, out: torch.Tensor) -> None:
        """Gradient into out, for a kernel that holds `count` rows. self.now: weight and width of every scale, the width in units of the kernel."""
        self.now = self.links.passed(count)
        weights, widths = zip(*self.now)
        self.links.attract(Y, weights, out, widths=widths)
        for push, (weight, width) in zip(self.pushes, self.now):
            if weight > 0.0:
                out.add_(push(Y / width, normalised=False)[0], alpha=weight / width)
