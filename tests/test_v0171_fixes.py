"""Regression tests for MERIDIAN v0.17.1 root-cause fixes."""
from __future__ import annotations

import numpy as np
import pytest
import torch


def test_v0171_t087_near_duplicate_h2_scale():
    """T-087 multiplicity-separated float32 tolerance prevents near-duplicate h2_hm collapse & snapping."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics

    rng = np.random.default_rng(7)
    ang = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    Y_ref = np.column_stack([10.0 * np.cos(ang), 10.0 * np.sin(ang)]).astype(np.float32)
    Y_ref[1] = Y_ref[0] + np.array([3e-4, 0.0], dtype=np.float32)
    X_ref = rng.normal(0.0, 1.0, (20, 8)).astype(np.float32)
    X_ref[1] = X_ref[0] + rng.normal(0.0, 1e-4, 8).astype(np.float32)

    q_idx = torch.arange(15, dtype=torch.long).unsqueeze(0)
    q_d = torch.linspace(1.0, 2.0, 15, dtype=torch.float32).unsqueeze(0)
    ood_st = fit_ood_state(torch.randint(0, 20, (20, 15)), torch.rand(20, 15) + 0.5)
    dev_st = {
        "X_ref": torch.as_tensor(X_ref), "Y_ref": torch.as_tensor(Y_ref),
        "Z_ref": torch.as_tensor(Y_ref[:4]), "m_tilde": torch.ones(4) / 4.0,
    }
    out = place_queries_with_diagnostics(None, q_idx, q_d, dev_st, ood_st, 1.0, 1.0, return_diagnostics=False)
    y_got = out["Y"][0].numpy()
    d_min_ref = float(np.min(np.linalg.norm(Y_ref - y_got[None, :], axis=1)))
    assert d_min_ref > 0.1, f"Near-duplicate pair collapsed h2_hm and snapped query to Y_ref (d_min={d_min_ref:.3e})"


def test_v0171_exact_cic_self_energy_positivity_2d_and_3d():
    """Exact per-particle 2f(1-f) CIC self-energy matches explicit non-self corner sums & never over-subtracts."""
    from meridian.primitives import fft_cauchy_repulsion_2d
    from meridian._nd import fft_cauchy_repulsion_3d

    G = 64
    rng = np.random.default_rng(17)
    pts2 = rng.uniform(-5.0, 5.0, (17, 2)).astype(np.float32)
    pts2[1] = np.array([-5.0, -5.0], dtype=np.float32)
    pts2[2] = np.array([5.0, 5.0], dtype=np.float32)
    h_est = (10.0 + 2.0 * (0.14 * 10.0 + 0.01)) / (G - 1)
    orig_est = -5.0 - (0.14 * 10.0 + 0.01)
    pts2[0] = np.array([orig_est + 31.5 * h_est, orig_est + 31.5 * h_est], dtype=np.float32)
    m = np.ones(17, dtype=np.float32); m[0] = 500.0

    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devs:
        Yt = torch.tensor(pts2, device=dev, dtype=torch.float32)
        mt = torch.tensor(m, device=dev, dtype=torch.float32)
        q_lo = Yt.amin(dim=0); q_hi = Yt.amax(dim=0)
        span = (q_hi - q_lo).clamp_min(1e-3); pad = 0.14 * span + 1e-2
        orig = q_lo - pad; h = float((span + 2.0 * pad).max().item()) / (G - 1)
        u = ((Yt[:, 0] - orig[0]) / h).double(); v = ((Yt[:, 1] - orig[1]) / h).double()
        ix = torch.floor(u).long(); iy = torch.floor(v).long()
        fx = u - ix.double(); fy = v - iy.double()
        cx = torch.stack([ix, ix + 1, ix, ix + 1], dim=1)
        cy = torch.stack([iy, iy, iy + 1, iy + 1], dim=1)
        cw = torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], dim=1) * mt.double()[:, None]
        z_exact_nonself = 0.0
        for i in range(len(pts2)):
            for j in range(len(pts2)):
                if i == j: continue
                dx2 = ((cx[i, :, None] - cx[j, None, :]).double() * h) ** 2
                dy2 = ((cy[i, :, None] - cy[j, None, :]).double() * h) ** 2
                z_exact_nonself += float((cw[i, :, None] * cw[j, None, :] / (1.0 + dx2 + dy2)).sum().item())

        g_rep, z_got = fft_cauchy_repulsion_2d(Yt, grid_size=G, mass_pt=mt, box_cache={}, refresh_box=True)
        z_f = float(z_got)
        assert z_f > 0.5 * z_exact_nonself, f"{dev} 2D Z over-subtracted: got {z_f:.4f} vs exact {z_exact_nonself:.4f}"
        rel_err = abs(z_f - z_exact_nonself) / z_exact_nonself
        assert rel_err < 1e-3, f"{dev} 2D Z mismatch: got {z_f:.6f} vs exact {z_exact_nonself:.6f} (rel={rel_err:.2e})"
        assert torch.isfinite(g_rep).all()

    G3 = 32
    pts3 = rng.uniform(-5.0, 5.0, (17, 3)).astype(np.float32)
    pts3[1] = np.array([-5.0, -5.0, -5.0], dtype=np.float32)
    pts3[2] = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    h3_est = (10.0 + 2.0 * (0.10 * 10.0 + 1e-2)) / (G3 - 1)
    o3_est = -5.0 - (0.10 * 10.0 + 1e-2)
    pts3[0] = np.array([o3_est + 15.5 * h3_est] * 3, dtype=np.float32)
    for dev in devs:
        Y3 = torch.tensor(pts3, device=dev, dtype=torch.float32)
        m3 = torch.tensor(m, device=dev, dtype=torch.float32)
        g3, z3 = fft_cauchy_repulsion_3d(Y3, grid_size=G3, mass_pt=m3)
        assert float(z3) > 10.0, f"{dev} 3D Z over-subtracted: {float(z3):.4e}"
        assert torch.isfinite(g3).all()


def test_v0171_hub_only_sinkhorn_blocks_positive_spike():
    """Hub-only Sinkhorn (f <= 0) suppresses hubs while never letting a positive f_dual spike hijack weights."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics

    rng = np.random.default_rng(19)
    X_ref = rng.normal(0.0, 1.0, (30, 6)).astype(np.float32)
    Y_ref = rng.normal(0.0, 5.0, (30, 2)).astype(np.float32)
    Y_ref[0] = np.array([0.0, 0.0], dtype=np.float32)
    Y_ref[1] = np.array([0.2, 0.0], dtype=np.float32)
    Y_ref[2] = np.array([0.0, 0.2], dtype=np.float32)
    Y_ref[9] = np.array([50.0, 50.0], dtype=np.float32)

    q_idx = torch.tensor([[0, 1, 2, 9]], dtype=torch.long)
    q_d = torch.tensor([[0.1, 0.12, 0.15, 2.0]], dtype=torch.float32)
    f_spike = torch.zeros(30, dtype=torch.float32); f_spike[9] = 40.0
    ood_st = fit_ood_state(torch.randint(0, 30, (30, 4)), torch.rand(30, 4) + 0.2)
    dev_st = {
        "X_ref": torch.as_tensor(X_ref), "Y_ref": torch.as_tensor(Y_ref),
        "Z_ref": torch.as_tensor(Y_ref[:4]), "m_tilde": torch.ones(4) / 4.0,
        "sinkhorn_dual": f_spike, "sinkhorn_gamma": 0.8,
    }
    out = place_queries_with_diagnostics(None, q_idx, q_d, dev_st, ood_st, 1.0, 1.0, return_diagnostics=False)
    y_got = out["Y"][0].numpy()
    assert float(np.linalg.norm(y_got)) < 2.0, f"Positive f_dual spike hijacked query to {y_got}"


def test_v0171_capped_joint_uses_base_steps():
    """Capped joint partial_fit uses base_steps (<= 160) when n_update_epochs=None instead of scaling to 700."""
    import meridian.meridian as mm
    from meridian import MERIDIAN

    rng = np.random.default_rng(5)
    X0 = rng.normal(0.0, 1.0, (120, 10)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (600, 10)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, atlas_size=200, n_epochs=700)._fit_reference(X0, atlas=False)          # a model that does not keep every row

    seen_steps = []
    orig_ro = mm._run_optimization
    def spy_ro(*a, **kw):
        seen_steps.append(int(kw["n_total"]))
        return orig_ro(*a, **kw)
    mm._run_optimization = spy_ro
    try:
        m.partial_fit(X1, freeze_reference=False, atlas_size=200, n_update_epochs=None)
    finally:
        mm._run_optimization = orig_ro
    assert seen_steps and seen_steps[-1] == 160, f"Expected base_steps=160, got {seen_steps}"
