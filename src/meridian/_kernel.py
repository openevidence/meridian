"""The similarity of two rows on a 2-D map, and the pull of a link: the Cauchy density of the plane.

    K(d) = (1 + d^2 / a)^-a,   a = (p + 1) / 2 = 3 / 2 for the p = 2 dimensions of the map.

1 / (1 + d^2) is the Cauchy density of a line. In a plane its mass is infinite: of N rows, those beyond any radius outweigh those within it. Their push stretches a group that is one cloud, thins out
its edge, and what is linked a little better there is pinched off. The Cauchy density of p dimensions falls as d^-(p + 1), has a finite mass, and is that of a line along every line through the map.
The a below d^2 gives K the curvature of exp(-d^2) at 0, whatever p: near rows are held alike.

A link of affinity p_ij pulls with p_ij d / (1 + d^2 / a), and -ln K_ij grows by 2 a for every e-fold of distance. A force that competes with links over long distances therefore has to grow by the
factor a against its weight under the density of a line.
"""
from __future__ import annotations

import numpy as np

A = 1.5                      # a


def flat(source: str) -> str:
    """Kernel text in which FLAT stands for 1 / a, and TAIL for a."""
    return source.replace("FLAT", f"(1.f/{A}f)").replace("TAIL", f"{A}f")


def smooth(s, inverse, order=1, degree=5):
    """What a mesh carries of s^-a (order 1) or of s^-(a + 1), the rows held (order 2), s = 1 + d^2 / a, if direct pairs reach to s = T = 1 / inverse: beyond T all of it, within T its Taylor polynomial at
    T, of this degree or one less. The second is the derivative of the first."""
    b, exponent = np.minimum(1.0 / np.asarray(s, np.float64), inverse), A + order - 1.0
    w, term, total = 1.0 - s * b, 1.0, 1.0
    for n in range(degree + 1 - order):
        term = term * w * (exponent + n) / (n + 1)
        total = total + term
    return b ** exponent * total
