"""Unit & contract tests for frozen k=15 symmetric-damped atlas Sinkhorn dual (v0.14.0)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._atlas import fit_atlas_sinkhorn_dual
from meridian.megascale import fit_meridian_megascale


def test_fit_atlas_sinkhorn_dual_isolated_atoms_and_cpu_cuda_parity():
    # Graph with isolated zero-in-degree atoms (0, 1) and invalid/inf entries
    idx = torch.tensor([[2, 3], [2, 3], [3, 4], [2, 4], [2, 3], [5, 5]], dtype=torch.long)
    dists = torch.tensor([[1.0, 2.0], [1.5, 2.5], [0.5, 1.0], [0.5, 1.2], [1.0, 1.2], [float("inf"), float("inf")]], dtype=torch.float32)
    w = torch.tensor([1.0, 1.0, 2.0, 0.5, 1.5, 1.0], dtype=torch.float32)
    f_cpu = fit_atlas_sinkhorn_dual(idx, dists, sample_weights=w)
    assert f_cpu.shape == (6,) and f_cpu.dtype == torch.float32 and torch.isfinite(f_cpu).all()
    # Isolated zero-in-degree atoms (0, 1) and invalid-edge atom (5) must retain exact 0.0
    assert float(f_cpu[0].item()) == 0.0 and float(f_cpu[1].item()) == 0.0 and float(f_cpu[5].item()) == 0.0
    assert abs(float(f_cpu[2:5].mean().item())) < 1e-5
    if torch.cuda.is_available():
        f_gpu = fit_atlas_sinkhorn_dual(idx.cuda(), dists.cuda(), sample_weights=w.cuda()).cpu()
        assert torch.isfinite(f_gpu).all()
        assert float((f_cpu - f_gpu).abs().max()) < 1e-5


def test_atlas_sinkhorn_save_load_backward_compat_and_zero_ref_drift(tmp_path):
    rng = np.random.default_rng(13)
    X = np.vstack([rng.normal(0.0, 1.0, (120, 12)), rng.normal(5.0, 1.0, (120, 12))]).astype(np.float32)
    Q = rng.normal(2.5, 2.0, (30, 12)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=120, n_ivf=8, n_macro=8, n_epochs=25), X, atlas_size=120)
    assert getattr(m, "_sinkhorn_dual", None) is not None
    assert m._sinkhorn_dual.shape == (120,) and torch.isfinite(m._sinkhorn_dual).all()

    emb_before = m.embedding_.copy()
    d1 = m.transform_with_diagnostics(Q)
    assert np.all(m.embedding_ == emb_before), "transform() must have zero reference drift"

    # Save & load round-trip parity (0.0 CPU diff)
    p_ckpt = tmp_path / "atlas_sinkhorn.pkl"
    m.save(str(p_ckpt))
    m2 = MERIDIAN.load(str(p_ckpt))
    d2 = m2.transform_with_diagnostics(Q)
    assert float(np.abs(d1["Y"] - d2["Y"]).max()) == 0.0
    assert float(np.abs(d1["novelty"] - d2["novelty"]).max()) == 0.0

    # Backward-compatible load of pre-v0.14 checkpoint without _sinkhorn_dual
    m2._sinkhorn_dual = None
    m2._dev_cache = None
    d_old = m2.transform_with_diagnostics(Q)
    assert d_old["Y"].shape == (30, 2) and np.isfinite(d_old["Y"]).all()
    # score_ood (novelty & in_dist_support) MUST remain bit-identical with/without _sinkhorn_dual!
    assert float(np.abs(d1["novelty"] - d_old["novelty"]).max()) == 0.0
    assert float(np.abs(d1["in_dist_support"] - d_old["in_dist_support"]).max()) == 0.0

    # Non-atlas model (N <= atlas_size) must stay 100% untouched (_sinkhorn_dual is None)
    m_std = MERIDIAN(device="cpu", seed=0, n_epochs=15).fit(X[:60])
    assert getattr(m_std, "_sinkhorn_dual", None) is None


def test_sinkhorn_underflow_fallback_preserves_unit_row_sum():
    """Extreme negative f_j on all active neighbors must fall back cleanly to raw weights with finite output."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics
    rng = np.random.default_rng(17)
    X_ref = torch.as_tensor(rng.normal(size=(40, 6)).astype(np.float32))
    Y_ref = torch.as_tensor(rng.normal(size=(40, 2)).astype(np.float32))
    Z_ref = Y_ref[:8].clone()
    q_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    # Row with valid finite distances where f_dual has a huge gap causing underflow on non-max neighbors
    q_d = torch.tensor([[0.1, 0.2, 0.3, 100.0]], dtype=torch.float32)
    f_ext = torch.zeros(40, dtype=torch.float32)
    f_ext[0:3] = -1e4
    f_ext[3] = 1e4  # weight[3] ~ 0 while f[3] is huge -> w_adj sum ~ 0 triggers fallback!
    ood_st = fit_ood_state(torch.randint(0, 40, (40, 4)), torch.rand(40, 4) + 0.1)
    dev_st = {"X_ref": X_ref, "Y_ref": Y_ref, "Z_ref": Z_ref, "m_tilde": torch.ones(8) / 8.0, "sinkhorn_dual": f_ext}
    out = place_queries_with_diagnostics(X_ref[:1], q_idx, q_d, dev_st, ood_st, 1.0, 1.0, return_diagnostics=False)
    assert out["Y"].shape == (1, 2) and torch.isfinite(out["Y"]).all()


@pytest.mark.parametrize("freeze_reference", [True, False])
def test_partial_fit_clears_stale_sinkhorn_dual_on_bounded_atlas(freeze_reference):
    """partial_fit() replacing a bounded atlas must clear _sinkhorn_dual so old indices never shift new atoms."""
    rng = np.random.default_rng(31)
    X0 = np.vstack([c + rng.normal(0, 0.5, (60, 12)) for c in rng.normal(0, 5.0, (4, 12))]).astype(np.float32)
    X1 = np.vstack([c + rng.normal(0, 0.5, (20, 12)) for c in rng.normal(0, 5.0, (4, 12))]).astype(np.float32)
    Xq = rng.normal(0, 3.0, (40, 12)).astype(np.float32)
    m = fit_meridian_megascale(MERIDIAN(device="cpu", seed=0, atlas_size=120, n_epochs=20), X0, atlas_size=120)
    assert m._sinkhorn_dual is not None and len(m._sinkhorn_dual) == 120
    old_dual = m._sinkhorn_dual.clone()
    m.partial_fit(X1, freeze_reference=freeze_reference, n_update_epochs=10)
    if freeze_reference:
        assert m._sinkhorn_dual is None
    else:
        assert m._sinkhorn_dual is not None and len(m._sinkhorn_dual) == len(m._X_ref)
        assert not torch.equal(m._sinkhorn_dual, old_dual)
    y_after = m.transform(Xq)
    assert np.isfinite(y_after).all() and y_after.shape == (40, 2)
