"""The scales that the kernel of a map has passed (2-D maps).

Every level of far links is kept as a scale of its own, by the KL divergence between its links and the
similarities of the map under a kernel that holds as many rows as they reach.
"""
from __future__ import annotations

from . import _arrays as xp


class CoarseScales:
    """The weighted sum, over the levels of `links` (a FarLinks with at least one), of their KL divergences.

    push: a CauchyRepulsion2D. On CUDA with a mesh, resolved scales share one Parseval pass (`push.combine`);
    on CPU or exact no-mesh mode, each level keeps its own mesh sharing `push`'s row buffers.
    """

    def __init__(self, links, push, grid_size: int | None = None):
        self.links, self.push, self.now = links, push, []
        self.use_combine = push.dev.type == "cuda" and not getattr(push, "exact_only", False)
        self.pushes = [] if self.use_combine else [type(push)(push.N, push.dev, grid_size, share=push) for _ in range(links.levels)]

    @xp.no_grad()
    def __call__(self, Y: xp.Tensor, count: float, out: xp.Tensor) -> None:
        """Gradient into out, for a kernel that holds `count` rows."""
        self.now = self.links.passed(count)
        weights, widths = zip(*self.now)
        self.links.attract(Y, weights, out, widths=widths)
        if self.use_combine:
            self.push.combine(Y, self.now, out)
        else:
            for push, (weight, width) in zip(self.pushes, self.now):
                if weight > 0.0:
                    out.add_(push(Y / width, balanced=False)[0], alpha=weight / width)
