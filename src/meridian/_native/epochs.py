"""A clock for the repeated steps of a planar map.

The schedule is known at the start of a solve, not the forces, counts,
normalizers or growth. Keep these on the stream with the rows. Read them
back only when a piece can move or when returning the map. A captured
step has fixed operand addresses; the clock, not a Python branch taken
while tracing, selects each successive set of weights.
"""
from __future__ import annotations

from .. import _arrays as xp
from .graph import Steps


_CONTROL = r"""
// clock = [epoch, order age, coarse age, error,
//          count, rho, mu, order weight]. Table columns are path,
// a row's own part in the order, matching weights, passed weights, widths.
extern "C" __global__ void begin(const double* table, const double* clock,
                                float* slots, int* span, int levels) {
    int j = threadIdx.x;
    if (j == 0) {
        const double* row = table + (long long)clock[0] * (2 + 3 * levels);
        slots[0] = (float)row[1];
        int first = levels, last = 0;
        for (int i = 0; i < 3 * levels; ++i) {
            float v = row[2 + i];
            slots[1 + i] = i < 2 * levels ? v : v * v;
            if (i < levels && row[2 + i] != 0.) {
                first = min(first, i);
                last = i + 1;
            }
        }
        span[0] = last ? first : 0;
        span[1] = last;
    }
}

// Same double-precision controller as optimize_all_rows. Keep the
// multiply and add roundings separate at the active-force boundary.
extern "C" __global__ void feedback(const double* table, double* clock,
        const double* sums, float* step, int n, int levels, int linked,
        int update_order, int update_scales) {
    if (threadIdx.x) return;
    const double path = table[(long long)clock[0] * (2 + 3 * levels)];
    clock[0] += 1.;
    if (!isfinite(sums[0] + sums[2] + sums[3])) {
        clock[3] = 1.;
        return;
    }
    const double count = fmax(sums[1], 1.e-12);
    const double outward = fmax(-sums[2], 1.e-30);
    const double stretch = sums[4];
    const double aged = update_order ? 1. : clock[1];
    const double slowed = update_scales ? 1. : clock[2];
    const double kept = fmax(sums[3], 0.) / outward;
    const double taken = fmax(-aged * sums[5] / fmax(sums[6], 1.e-300), 0.);
    const double free = 1. / fmax(kept + taken, 1.e-30);
    const double rho = fmin(free, 1.), w_order = fmin(free, 0.5 * (1. + free));
    const double rest = 1. - __dmul_rn(rho, kept) - __dmul_rn(w_order, taken);
    const double mu = linked && stretch > 0. ? fmax(rest, 0.) * outward / stretch : 0.;
    const double lag = (log(count) - path) / fmin(fmax(2. * outward, 1.e-6), 2.);
    const double grown = exp(fmin(fmax(lag, -0.5), 0.5));
    clock[1] = aged / grown;
    clock[2] = slowed / grown;
    clock[4] = count;
    clock[5] = rho;
    clock[6] = mu;
    clock[7] = w_order;
    step[0] = (float)rho;
    step[1] = (float)mu;
    step[2] = (float)(w_order * aged);
    step[3] = (float)slowed;
    step[4] = (float)grown;
    step[5] = (float)(sums[7] / n);
    step[6] = (float)(sums[8] / n);
}

// For B with zero row sums, (B z)_i = sum_j B_ij (z_j-z_i).
// Contract those differences directly instead of forming a second
// distance matrix, negating its row sums and multiplying two wide
// matrices by two columns. The second pass applies the same inverse.
extern "C" __global__ void contract(const double2* z, const double* matrix,
        double2* dest, int n, int relative) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    double x = 0., y = 0.;
    double2 origin = relative ? z[i] : make_double2(0., 0.);
    for (int j=lane; j<n; j+=32) {
        double2 v = z[j];
        double dx = relative ? origin.x - v.x : v.x;
        double dy = relative ? origin.y - v.y : v.y;
        double a = matrix[(long long)i*n+j];
        if (relative) a /= fmax(sqrt(__dmul_rn(dx,dx) + __dmul_rn(dy,dy)), 1.e-12);
        x += dx * a;
        y += dy * a;
    }
    for (int d=16; d>0; d/=2) {
        x += __shfl_down_sync(0xffffffffu, x, d);
        y += __shfl_down_sync(0xffffffffu, y, d);
    }
    if (!lane) dest[i] = make_double2(x,y);
}
"""


def stress(z, matrix, inverse, other):
    n = len(z)
    t = xp.empty_like(z)
    gpu = z.gpu
    gpu.launch(_CONTROL, "contract", (z, matrix, t, n, 1), (n+7)//8)
    gpu.launch(_CONTROL, "contract", (t, inverse, other, n, 0), (n+7)//8)


class Clock:
    def __init__(self, y, links, order, schedule):
        self.dev = y.gpu
        self.levels = d = links.levels
        rows = []
        for path, target, renew, refresh, move, matching in schedule:
            scales = links.passed(target)
            rows.append([path, order.own(target) if order is not None else 1.0, *matching, *(w for w, _ in scales), *(s for _, s in scales)])
        self.plan = y.new_tensor(rows, dtype=xp.float64)
        self.values = y.new_tensor([0., float(order is not None), float(d > 0),
                                    0., 0., 0., 0., 0.], dtype=xp.float64)
        self.span = y.new_empty(2, dtype=xp.int32)
        self.step = y.new_zeros(7)
        self.slots = y.new_empty(1 + 3*d)
        self.own = self.slots[:1]
        self.weights = self.slots[1:1+d]
        self.coarse = self.slots[1+d:1+2*d]
        self.widths = self.slots[1+2*d:]
        self.unit = y.new_ones(d)

    def begin(self):
        self.dev.launch(_CONTROL, "begin", (self.plan, self.values, self.slots, self.span, self.levels), 1, 1)

    def balance(self, sums, n, linked, refresh, renew):
        args = self.plan, self.values, sums, self.step, n, self.levels
        self.dev.launch(_CONTROL, "feedback", (*args, int(linked), int(refresh), int(renew)), 1, 1)

    def read(self, epoch):
        done, _, _, failed, count, rho, mu, w_order = self.values.tolist()
        if failed:
            raise FloatingPointError("The map contains non-finite coordinates")
        if done != epoch + 1:
            raise RuntimeError("Incomplete CUDA step sequence")
        return count, rho, mu, w_order


class Mesh:
    """Device state between ordinary steps and data-dependent moves.

    The box and the list of active scales depend on the latest map. Run
    that planning first. No plan relies on last iteration's coordinates.
    On a fixed shape both Green functions, both fields, the local pairs
    and the balance are part of the step. A fringe needs a variable
    list of row IDs and is executed on the same stream without capture.
    """

    def __init__(self, push):
        self.push = push
        self.owner = None

    def plan(self, y, steps):
        p = self.push
        self.outside = p.geometry(y)
        owner, updates = p.plan()
        if owner != self.owner:
            steps.clear()
            self.owner = owner
        if updates:
            p.mesh.refresh(updates[0])
            if p.outer is not None:
                p.outer.refresh(updates[1])
        return p.G, p.near, p.nc, p.outer is not None

    def __call__(self, y):
        p = self.push
        total = p.field(y, self.outside, True, p.balance.weight, updates=())
        p.balance.update(p.load, p.held, total)
        return p.grad, total


def solve(y, graph, links, push, scales, order, moves, vel, gain, near, near_mass,
          far, far_mass, ordered, slow, schedule, stable, lr):
    """Execute full-map updates with a fixed stream and a changing geometry."""
    from .._allrows import _balance, _run, _MOMENTUM
    from .direct import Direct

    mesh = None if isinstance(push, Direct) else Mesh(push)
    n = len(y)
    clock = Clock(y, links, order, schedule)
    epochs = Steps()

    def advance():
        clock.begin()
        if passed is not None:
            links.device_pull(y, clock.coarse, clock.widths, slow, None, passed, links.levels)
            push.broad(y, slow, clock.coarse, clock.widths, passed)
        rep, total = push(y, count=True) if mesh is None else mesh(y)
        graph.attract(y, near)
        if refresh:
            order(y, ordered, clock.own)
        if far is not None:
            links.device_pull(y, clock.weights, clock.unit, far, far_mass, 0, 0, span=clock.span)
        sums = _balance(y, rep, near, far, ordered, total, push.held)
        clock.balance(sums, n, far is not None, refresh, renew)
        args = y, vel, gain, rep, near, near_mass, far, far_mass, ordered, slow, clock.step
        _run(b"scheduled_step", args, (n, stable, lr, _MOMENTUM), n)

    try:
        for i, (_, target, renew, refresh, move, weights) in enumerate(schedule):
            refresh = refresh and order is not None
            passed = None
            if scales is not None and renew:
                if mesh is None:
                    scales.now = links.passed(target)
                    passed = sum(w == 0.0 for w, _ in scales.now)
                else:
                    scales(y, target, slow)
            shape = None if mesh is None else mesh.plan(y, epochs)
            if mesh is not None and push.max_far:
                advance()
            else:
                epochs.run((renew, refresh, passed, shape), advance)
            if move:
                count, rho, mu, w_order = clock.read(i)
                moves(y, vel, push, scales, count, rho, [mu / rho * w for w in weights], w_order)
        clock.read(len(schedule) - 1)
    finally:
        epochs.clear()
        if hasattr(push, "_coarse"):
            push._coarse = None
