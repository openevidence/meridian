"""Exact, zero-cheating 6-axis manifold evaluation harness for UMAP-successor benchmarking."""
from __future__ import annotations
import time
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics import silhouette_score, roc_auc_score
import torch


def _sq_distances(Q: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances from coordinate differences in float64.

    |q|^2 + |x|^2 - 2 q.x cancels when the data lie far from the origin, so a pure translation
    changes the ranking. Differences are taken first here, avoiding that subtraction. Input rounding still matters.
    """
    return torch.cdist(Q, X, compute_mode="donot_use_mm_for_euclid_dist").square_()


def _exact_knn(X: np.ndarray, Q: np.ndarray, k: int, exclude_self: bool = False, device: str = "cuda",
               query_ids: np.ndarray | None = None) -> np.ndarray:
    """Exact top-k Euclidean neighbors of Q in X using batched PyTorch (GPU if available, else CPU).

    With exclude_self, query_ids[i] is the row of X that Q[i] is. It may be left out only if Q is X. Ties follow torch.topk.
    """
    use_gpu = (device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    X_t = torch.as_tensor(X, dtype=torch.float64, device=dev)
    Q_t = torch.as_tensor(Q, dtype=torch.float64, device=dev)
    N = X_t.shape[0]
    M = Q_t.shape[0]
    if exclude_self:
        if query_ids is None:
            if Q is not X:
                raise ValueError("exclude_self needs query_ids unless Q is X")
            query_ids = np.arange(N)
        query_ids = np.asarray(query_ids)
        if (query_ids.shape != (M,) or query_ids.dtype.kind not in "iu"
                or np.any(query_ids < 0) or np.any(query_ids >= N)):
            raise ValueError("query_ids must hold one row of X per query")
        ids = torch.as_tensor(query_ids, dtype=torch.long, device=dev)
    if not 1 <= k <= N - int(exclude_self):
        raise ValueError(f"k={k} outside 1..{N - int(exclude_self)}")
    bs = 1024 if use_gpu else 256
    out = np.empty((M, k), dtype=np.int32)
    with torch.no_grad():
        for i in range(0, M, bs):
            d2 = _sq_distances(Q_t[i:i+bs], X_t)
            if exclude_self:
                d2[torch.arange(len(d2), device=dev), ids[i:i+bs]] = float("inf")
            out[i:i+bs] = torch.topk(d2, k=k, dim=1, largest=False, sorted=True).indices.cpu().numpy()
    return out


def _exact_trust_cont(X: np.ndarray, Y: np.ndarray, probe_idx: np.ndarray, k: int = 15, device: str = "cuda") -> tuple[float, float, float, float]:
    """Exact Venna-Kaski Trustworthiness & Continuity + exact k-NN recall (k=15 and k=100) on probe_idx against FULL X, Y."""
    use_gpu = (device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    X_t = torch.as_tensor(X, dtype=torch.float64, device=dev)
    Y_t = torch.as_tensor(Y, dtype=torch.float64, device=dev)
    N = X.shape[0]
    P = len(probe_idx)
    if not P or not 1 <= k < N / 2:
        raise ValueError("trustworthiness requires probes and 1 <= k < N/2")
    k_meso = min(100, N - 1)
    if k > k_meso:
        raise ValueError("k cannot exceed 100")

    t_sum = 0.0
    c_sum = 0.0
    rec15_sum = 0.0
    rec100_sum = 0.0
    bs = 256 if use_gpu else 64

    with torch.no_grad():
        for start in range(0, P, bs):
            p_ids = probe_idx[start:start+bs]
            p_t = torch.as_tensor(p_ids, dtype=torch.long, device=dev)
            dx2 = _sq_distances(X_t[p_t], X_t)
            dy2 = _sq_distances(Y_t[p_t], Y_t)
            # Set self distance to +inf so self is never a neighbor
            row_range = torch.arange(len(p_ids), device=dev)
            dx2[row_range, p_t] = float("inf")
            dy2[row_range, p_t] = float("inf")

            _, nx_100 = torch.topk(dx2, k=k_meso, dim=1, largest=False, sorted=True)
            _, ny_100 = torch.topk(dy2, k=k_meso, dim=1, largest=False, sorted=True)
            nx_15 = nx_100[:, :k]
            ny_15 = ny_100[:, :k]

            # Gather distances of ny_15 in X, and compute exact rank in dx2
            dx_at_ny = torch.gather(dx2, 1, ny_15)  # (B, k)
            # Rank of j in X = number of points strictly closer in X than j (1-indexed among non-self)
            # Compare dx2 (B, N) < dx_at_ny (B, k) -> sum over N
            # Memory-safe loop over k=15 columns
            for col in range(k):
                # Trustworthiness: rank in X of the col-th Y-neighbor
                r_x = (dx2 < dx_at_ny[:, col:col+1]).sum(dim=1) + 1  # 1-indexed
                excess_t = torch.clamp(r_x - k, min=0)
                t_sum += float(excess_t.sum().item())

            dy_at_nx = torch.gather(dy2, 1, nx_15)
            for col in range(k):
                r_y = (dy2 < dy_at_nx[:, col:col+1]).sum(dim=1) + 1
                excess_c = torch.clamp(r_y - k, min=0)
                c_sum += float(excess_c.sum().item())

            # Exact recall@15 and recall@100
            nx15_np = nx_15.cpu().numpy()
            ny15_np = ny_15.cpu().numpy()
            nx100_np = nx_100.cpu().numpy()
            ny100_np = ny_100.cpu().numpy()
            for b in range(len(p_ids)):
                rec15_sum += len(set(nx15_np[b]).intersection(ny15_np[b])) / k
                rec100_sum += len(set(nx100_np[b]).intersection(ny100_np[b])) / k_meso

    denom = P * k * (2.0 * N - 3.0 * k - 1.0)
    trust = 1.0 - (2.0 / denom) * t_sum
    cont = 1.0 - (2.0 / denom) * c_sum
    return float(trust), float(cont), float(rec15_sum / P), float(rec100_sum / P)


def procrustes_r2(Y1: np.ndarray, Y2: np.ndarray, max_n: int = 20000, seed: int = 42) -> float:
    """Orthogonal Procrustes R^2 (invariant to rotation, reflection, scale, translation)."""
    N = len(Y1)
    if N > max_n:
        idx = np.random.default_rng(seed).choice(N, size=max_n, replace=False)
        A = Y1[idx].astype(np.float64)
        B = Y2[idx].astype(np.float64)
    else:
        A = Y1.astype(np.float64)
        B = Y2.astype(np.float64)
    A = A - A.mean(0, keepdims=True)
    B = B - B.mean(0, keepdims=True)
    na = np.linalg.norm(A)
    nb = np.linalg.norm(B)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    A /= na
    B /= nb
    R, _ = orthogonal_procrustes(B, A)
    B_aligned = B @ R
    # Optimal scalar s
    s = float(np.sum(A * B_aligned))
    res = np.sum((A - s * B_aligned) ** 2)
    return float(max(0.0, 1.0 - res))


def evaluate_embedding(
    X: np.ndarray,
    Y: np.ndarray,
    y: np.ndarray | None = None,
    probe_n: int = 3000,
    pair_n: int = 50000,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute exact 6-axis quantitative metrics for a 2D embedding Y of X."""
    rng = np.random.default_rng(seed)
    N = len(X)
    probe_idx = rng.choice(N, size=min(probe_n, N), replace=False)
    probe_idx.sort()

    # Axis 1 & 2: Exact Trustworthiness, Continuity, 15-NN recall, 100-NN recall
    trust15, cont15, rec15, rec100 = _exact_trust_cont(X, Y, probe_idx, k=15, device=device)

    metrics: dict[str, float] = {
        "trust15": trust15,
        "cont15": cont15,
        "knn15_recall": rec15,
        "meso100_recall": rec100,
    }

    # Axis 3: Global pairwise distance Spearman r (50k exact deterministic random pairs)
    i_idx = rng.integers(0, N, size=pair_n)
    j_idx = rng.integers(0, N, size=pair_n)
    neq = i_idx != j_idx
    i_idx, j_idx = i_idx[neq], j_idx[neq]
    dx = np.linalg.norm(X[i_idx] - X[j_idx], axis=1)
    dy = np.linalg.norm(Y[i_idx] - Y[j_idx], axis=1)
    metrics["global_spearman"] = float(spearmanr(dx, dy).statistic)

    if y is not None:
        # 15-NN label purity on ALL probe points against FULL Y
        ny15 = _exact_knn(Y, Y[probe_idx], k=15, exclude_self=True, device=device, query_ids=probe_idx)
        purities = (y[ny15] == y[probe_idx][:, None]).mean(axis=1)
        metrics["knn15_purity"] = float(np.mean(purities))

        # Macro-class purity (classes weighted equally). Classes with fewer than 3 probes are left out of
        # knn15_macro_purity: how many, and the mean over every class that was probed, are reported next to it.
        uniq = np.unique(y)
        counts = np.array([int(np.sum(y[probe_idx] == c)) for c in uniq])
        class_p = np.array([float(np.mean(purities[y[probe_idx] == c])) if n else np.nan for c, n in zip(uniq, counts)])
        kept = counts >= 3
        metrics["knn15_macro_purity"] = float(np.mean(class_p[kept])) if kept.any() else metrics["knn15_purity"]
        metrics["knn15_macro_purity_all_probed"] = float(np.mean(class_p[counts > 0]))
        metrics["knn15_macro_classes"] = float(np.sum(kept))
        metrics["knn15_macro_classes_omitted"] = float(np.sum(~kept))

        # Silhouette on a uniform sample of up to 10,000 rows.
        if len(uniq) >= 2:
            sil_idx = rng.choice(N, size=min(10000, N), replace=False)
            if 2 <= len(np.unique(y[sil_idx])) < len(sil_idx):
                metrics["silhouette_2d"] = float(silhouette_score(Y[sil_idx], y[sil_idx]))

        # Inter-cluster centroid global geometry & mesoscale centroid k-NN
        if len(uniq) >= 4:
            cx = np.vstack([X[y == c].mean(0) for c in uniq])
            cy = np.vstack([Y[y == c].mean(0) for c in uniq])
            d_cx = pdist(cx)
            d_cy = pdist(cy)
            metrics["centroid_spearman"] = float(spearmanr(d_cx, d_cy).statistic)

            k_c = min(5, len(uniq) - 1)
            mx = cdist(cx, cx)
            my = cdist(cy, cy)
            np.fill_diagonal(mx, np.inf)
            np.fill_diagonal(my, np.inf)
            nn_x = np.argsort(mx, axis=1)[:, :k_c]
            nn_y = np.argsort(my, axis=1)[:, :k_c]
            c_rec = np.mean([len(set(nn_x[c]).intersection(nn_y[c])) / k_c for c in range(len(uniq))])
            metrics["centroid_knn5_recall"] = float(c_rec)

    return metrics


def evaluate_transform(
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    y_ref: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    y_test: np.ndarray,
    novelty_in: np.ndarray | None = None,
    X_ood: np.ndarray | None = None,
    Y_ood: np.ndarray | None = None,
    novelty_ood: np.ndarray | None = None,
    device: str = "cuda",
) -> dict[str, float]:
    """Evaluate out-of-sample transform() accuracy, global fidelity, and OOD novelty AUROC."""
    rng = np.random.default_rng(42)
    M = len(X_test)
    probe = rng.choice(M, size=min(2000, M), replace=False)

    # Local 15-NN recall & purity of held-out points in reference
    nx15 = _exact_knn(X_ref, X_test[probe], k=15, exclude_self=False, device=device)
    ny15 = _exact_knn(Y_ref, Y_test[probe], k=15, exclude_self=False, device=device)
    rec = float(np.mean([len(set(nx15[i]).intersection(ny15[i])) / 15.0 for i in range(len(probe))]))
    pur = float(np.mean(y_ref[ny15] == y_test[probe, None]))

    # Global distance Spearman between test points and random ref points
    r_idx = rng.integers(0, len(X_ref), size=30000)
    t_idx = rng.integers(0, M, size=30000)
    dx = np.linalg.norm(X_test[t_idx] - X_ref[r_idx], axis=1)
    dy = np.linalg.norm(Y_test[t_idx] - Y_ref[r_idx], axis=1)
    g_sp = float(spearmanr(dx, dy).statistic)

    out = {
        "oos_knn15_recall": rec,
        "oos_knn15_purity": pur,
        "oos_global_spearman": g_sp,
    }
    if novelty_in is not None and novelty_ood is not None:
        scores = np.concatenate([novelty_in, novelty_ood])
        labels = np.concatenate([np.zeros(len(novelty_in)), np.ones(len(novelty_ood))])
        out["ood_novelty_auroc"] = float(roc_auc_score(labels, scores))
    return out
