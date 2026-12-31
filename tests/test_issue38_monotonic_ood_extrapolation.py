"""Regression tests for openevidence/meridian#38: non-folding far-OOD extrapolation & place_landmarks parity."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from meridian import MERIDIAN


def _issue38_sheet(seed: int = 0, n_ref: int = 1000, d: int = 8, sigma: float = 0.15):
    rng = np.random.default_rng(seed)
    t_ref = rng.uniform(0.0, 10.0, size=n_ref)
    X_ref = np.zeros((n_ref, d), dtype=np.float32)
    X_ref[:, 0] = t_ref
    X_ref[:, 1] = rng.uniform(-3.0, 3.0, size=n_ref)
    X_ref += rng.normal(0.0, sigma, size=(n_ref, d)).astype(np.float32)
    t_q = np.linspace(0.0, 80.0, 81, dtype=np.float32)
    X_q = np.zeros((len(t_q), d), dtype=np.float32)
    X_q[:, 0] = t_q
    return X_ref, t_ref, X_q, t_q


def _project_axis(Y_ref: np.ndarray, t_r: np.ndarray, Y_q: np.ndarray) -> np.ndarray:
    beta = np.linalg.lstsq(np.column_stack([t_r, np.ones(len(t_r))]), Y_ref, rcond=None)[0][0]
    u = beta / np.linalg.norm(beta)
    ctr = Y_ref.mean(axis=0)
    pr = (Y_ref - ctr) @ u
    pq = (Y_q - ctr) @ u
    slope = np.polyfit(t_r, pr, 1)[0]
    return pq / slope


def _assert_monotone_extrapolation(Y_ref: np.ndarray, t_ref: np.ndarray, Y_q: np.ndarray, t_q: np.ndarray):
    assert np.all(np.isfinite(Y_q))
    pq = _project_axis(Y_ref, t_ref, Y_q)
    ext = t_q >= 10.0
    rho_all = float(spearmanr(t_q, pq).statistic)
    rho_ext = float(spearmanr(t_q[ext], pq[ext]).statistic)
    assert rho_all > 0.95, f"Full [0,80] extrapolation non-monotone: rho={rho_all:.4f}"
    assert rho_ext > 0.95, f"OOD [10,80] extrapolation folded back: rho_ext={rho_ext:.4f}"
    assert float(pq[-1]) > float(pq[ext][0]), f"t=80 folded inside t=10: {pq[-1]:.3f} <= {pq[ext][0]:.3f}"


def _assert_no_far_ood_foldback(Y_ref: np.ndarray, t_ref: np.ndarray, m: MERIDIAN, X_q: np.ndarray, t_q: np.ndarray):
    """Under v0.27.1 (1/(1+c*d^2)), t=80 and t=1e4 collapse back inside t=10 (pq <= pq[10]).

    Under v0.28.0 (1/sqrt(1+c*d^2)), far-OOD queries stay strictly outside the t=10 boundary (pq > pq[10] + 0.3)
    and never fold back toward the reference interior across any seed or CPU/GPU ISA.
    """
    Y_q = m.transform(X_q)
    assert np.all(np.isfinite(Y_q))
    pq = _project_axis(Y_ref, t_ref, Y_q)
    i10 = int(np.argmin(np.abs(t_q - 10.0)))
    X_inf = np.zeros((1, X_q.shape[1]), dtype=np.float32)
    X_inf[0, 0] = 1e4
    Y_inf = m.transform(X_inf)
    assert np.all(np.isfinite(Y_inf))
    pq_inf = float(_project_axis(Y_ref, t_ref, Y_inf)[0])
    assert float(pq[-1]) > float(pq[i10]) + 0.3, f"t=80 folded back toward t=10: {pq[-1]:.3f} vs {pq[i10]:.3f}"
    assert pq_inf > float(pq[i10]) + 0.3, f"t=1e4 folded back inside t=10: {pq_inf:.3f} vs {pq[i10]:.3f}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_issue38_compiled_cpu_monotone_ood_ray(seed):
    X_ref, t_ref, X_q, t_q = _issue38_sheet(seed)
    m = MERIDIAN(device="cpu", seed=seed).fit(X_ref)
    _assert_no_far_ood_foldback(m.embedding_, t_ref, m, X_q, t_q)


def test_issue38_portable_cpu_monotone_ood_ray(monkeypatch):
    import meridian._host as host

    X_ref, t_ref, X_q, t_q = _issue38_sheet(0)
    m = MERIDIAN(device="cpu", seed=0).fit(X_ref)
    monkeypatch.setattr(host, "available", lambda: False)
    _assert_no_far_ood_foldback(m.embedding_, t_ref, m, X_q, t_q)


def test_issue38_true_atlas_path_and_cpp_python_parity(monkeypatch):
    """True megascale _is_atlas=True path (ood.place_among_landmarks) must be monotone AND C++ == Python within 1e-5."""
    import meridian._arrays as xp
    import meridian._host as host
    from meridian.ood import place_among_landmarks

    X_ref, t_ref, X_q, t_q = _issue38_sheet(0, n_ref=1200, d=30, sigma=0.8)
    from meridian.megascale import fit_meridian_megascale
    m = fit_meridian_megascale(MERIDIAN(n_components=3, device="cpu", seed=0, atlas_size=400), X_ref, atlas_size=400)
    assert getattr(m, "_is_atlas", False) is True
    Y_q = m.transform(X_q)
    assert np.all(np.isfinite(Y_q))
    # Exact linear chart on place_among_landmarks: under v0.27.1 (1/(1+c*d^2)) t_q in [10, 80] folds back (rho=-1.0);
    # under v0.28.0 (1/sqrt(1+c*d^2)) it stays strictly monotone (rho > 0.999) on both C++ and Python!
    st_lin = {"X_ref": xp.as_tensor(X_ref[:400], dtype=xp.float32), "Y_ref": xp.as_tensor(X_ref[:400, :2].copy(), dtype=xp.float32)}
    d2_lin = ((X_q[:, None, :] - X_ref[None, :400, :]) ** 2).sum(axis=2)
    idx_lin = np.argsort(d2_lin, axis=1)[:, :15].astype(np.int64)
    d_lin = np.sqrt(np.take_along_axis(d2_lin, idx_lin, axis=1)).astype(np.float32)
    y_lin, _ = place_among_landmarks(xp.as_tensor(X_q), xp.as_tensor(idx_lin, dtype=xp.long), xp.as_tensor(d_lin), st_lin, steps=10, sensitivity=False)
    _assert_monotone_extrapolation(X_ref[:400, :2], t_ref[:400], y_lin.numpy(), t_q)

    # Direct C++ vs Python parity check on place_among_landmarks (both sensitivity=False & True)
    st = {"X_ref": xp.as_tensor(X_ref[:400], dtype=xp.float32), "Y_ref": xp.as_tensor(m.embedding_[:400], dtype=xp.float32)}
    d2 = ((X_q[:, None, :] - X_ref[None, :400, :]) ** 2).sum(axis=2)
    idx = np.argsort(d2, axis=1)[:, :15].astype(np.int64)
    d = np.sqrt(np.take_along_axis(d2, idx, axis=1)).astype(np.float32)
    q_t, idx_t, d_t = xp.as_tensor(X_q), xp.as_tensor(idx, dtype=xp.long), xp.as_tensor(d)

    # Spy on _host.run so compiled wheels prove C++ ACTUALLY executed for BOTH sensitivity=False & True!
    orig_run = host.run
    seen = []
    def spy_run(name, *args, **kwargs):
        ok = orig_run(name, *args, **kwargs)
        seen.append((name, bool(ok)))
        return ok
    monkeypatch.setattr(host, "run", spy_run)
    y_cpp0, g_cpp0 = place_among_landmarks(q_t, idx_t, d_t, st, steps=10, sensitivity=False)
    y_cpp, g_cpp = place_among_landmarks(q_t, idx_t, d_t, st, steps=10, sensitivity=True)
    assert g_cpp0 is None
    if host.available():
        assert seen == [("place_landmarks", True), ("place_landmarks", True)], f"C++ place_landmarks did not run: {seen}"
    y_cpp0_np, y_cpp_np, g_cpp_np = y_cpp0.numpy(), y_cpp.numpy(), g_cpp.numpy()
    monkeypatch.setattr(host, "available", lambda: False)
    y_py0, _ = place_among_landmarks(q_t, idx_t, d_t, st, steps=10, sensitivity=False)
    y_py, g_py = place_among_landmarks(q_t, idx_t, d_t, st, steps=10, sensitivity=True)
    y_py0_np, y_py_np, g_py_np = y_py0.numpy(), y_py.numpy(), g_py.numpy()

    scale = max(float(np.ptp(m.embedding_, axis=0).max()), 1.0)
    assert float(np.abs(y_cpp0_np - y_py0_np).max()) / scale < 1e-5
    assert float(np.abs(y_cpp_np - y_py_np).max()) / scale < 1e-5
    assert float(np.abs(g_cpp_np - g_py_np).max()) / max(float(np.abs(g_py_np).max()), 1.0) < 1e-4


def test_issue38_extreme_finite_ood_scales_1e2_to_1e35():
    X_ref, t_ref, _, _ = _issue38_sheet(0, n_ref=600)
    m = MERIDIAN(device="cpu", seed=0).fit(X_ref)
    scales = np.array([10.0, 1e2, 1e4, 1e7, 1e15, 1e25, 1e35], dtype=np.float32)
    X_ext = np.zeros((len(scales), X_ref.shape[1]), dtype=np.float32)
    X_ext[:, 0] = scales
    Y_ext = m.transform(X_ext)
    assert np.all(np.isfinite(Y_ext))
    pq = _project_axis(m.embedding_, t_ref, Y_ext)
    assert float(pq[1]) > float(pq[0]) + 0.3
    assert float(pq[-1]) > float(pq[0]) + 0.3


def test_issue38_cuda_monotone_ood_ray():
    import meridian._arrays as xp
    if xp._device(MERIDIAN(device="cuda")) is None and not xp.cuda.is_available():
        pytest.skip("CUDA not available")
    X_ref, t_ref, X_q, t_q = _issue38_sheet(0)
    m = MERIDIAN(device="cuda", seed=0).fit(X_ref)
    _assert_no_far_ood_foldback(m.embedding_, t_ref, m, X_q, t_q)
