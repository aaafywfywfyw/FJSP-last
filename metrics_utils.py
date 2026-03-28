"""
多目标指标公共工具（SP、IGD 等）。
"""
import numpy as np


def normalize_pareto_minmax(pareto_obj: np.ndarray) -> np.ndarray:
    """
    对当前 Pareto 解集按目标维做 min-max 归一化到约 [0,1]。
    某维极差为 0（所有点在该维相同）时，该维归一化后全为 0。

    用于 Spacing(SP) 等在归一化空间计算欧氏距离，避免量纲差异主导距离。
    """
    po = np.asarray(pareto_obj, dtype=float)
    if po.size == 0:
        return po
    min_v = np.min(po, axis=0)
    max_v = np.max(po, axis=0)
    span = max_v - min_v
    span = np.where(span < 1e-12, 1.0, span)
    return (po - min_v) / span


def _enriched_reference_pf(pareto_obj: np.ndarray) -> np.ndarray:
    """
    在离散 Pareto 前沿上加密参考点：原有点 + 沿各目标排序后相邻点的中点（去重）。
    无真实 PF 时，用此集合作为 IGD 的参考前沿近似（越小越好仍依赖与近似集重合程度）。
    """
    p = np.unique(np.asarray(pareto_obj, dtype=float), axis=0)
    if len(p) < 2:
        return p
    mids = []
    m = p.shape[1]
    for j in range(m):
        order = np.argsort(p[:, j])
        ps = p[order]
        mids.append((ps[:-1] + ps[1:]) / 2.0)
    m_all = np.vstack(mids)
    r = np.vstack([p, m_all])
    return np.unique(r, axis=0)


def inverted_generational_distance_normalized(
    reference_pf: np.ndarray,
    approx_pf: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """
    归一化 IGD（最小化问题，越小越好）。

    先将 reference 与 approx 合并，按维做 min-max 归一化（与 SP 的按集归一化一致思路），
    再在归一化空间中计算：
        IGD = (1/|R|) * sum_{r in R} min_{p in P} ||r - p||_2
    """
    r = np.asarray(reference_pf, dtype=float)
    p = np.asarray(approx_pf, dtype=float)
    if r.size == 0 or p.size == 0:
        return 0.0
    u = np.vstack([r, p])
    min_v = np.min(u, axis=0)
    max_v = np.max(u, axis=0)
    span = np.maximum(max_v - min_v, eps)
    rn = (r - min_v) / span
    pn = (p - min_v) / span
    # (nr, 1, m) - (1, np, m) -> (nr, np, m)
    diff = rn[:, np.newaxis, :] - pn[np.newaxis, :, :]
    dists = np.linalg.norm(diff, axis=2)
    dmin = np.min(dists, axis=1)
    return float(np.mean(dmin))


def compute_igd_normalized_pareto(pareto_approx: np.ndarray) -> float:
    """
    对当前算法输出的 Pareto 目标矩阵计算 IGD：
    - 参考集 R = 离散前沿加密（见 _enriched_reference_pf）
    - 近似集 P = 去重后的 pareto_approx
    - 距离在 R∪P 的联合 min-max 归一化空间中计算
    单点前沿时返回 0。
    """
    p = np.unique(np.asarray(pareto_approx, dtype=float), axis=0)
    if p.size == 0 or len(p) < 2:
        return 0.0
    ref = _enriched_reference_pf(p)
    return inverted_generational_distance_normalized(ref, p)
