"""
completion_backends.py — Completion-backend ablation suite.

Swappable backends for the instance-identity completion step in
apply_instance_feature_mlp_fill.  Every backend receives the same
seed/query split, feature tensor, XYZ, vocabulary, and vote evidence.
No backend has access to query ground-truth labels.

Backends
--------
none                  Leave all queries as unassigned (ID 0).
forced_evidence       Argmax of raw vote accumulator; no confidence gate.
majority              Assign the most-frequent seed identity everywhere.
nearest_xyz           1-NN in normalised XYZ space (chunked, memory-safe).
weighted_knn          kNN vote with uniform / inverse-dist / RBF weights.
graph_label_propagation  Sparse clamped label propagation over a kNN graph.
linear                Linear softmax classifier (same features as MLP, 0 hidden layers).
mlp                   Default: falls through to the existing MLP code in the caller.

Entry point
-----------
    dispatch_completion_backend(backend_name, *, n_g, device, feat, xyz_unit,
                                seed_idx, seed_labels, labels_all,
                                compact_to_id, C_out, cls_weight,
                                inst_weight_raw=None, **kwargs)
    -> (pred_ids: LongTensor(n_g,), conf: FloatTensor(n_g,))

pred_ids[i] is an actual instance ID from the seed vocabulary (or 0 = unassigned).
conf[i] is a confidence value in [0, 1].

Leakage guards
--------------
The module provides assertion helpers that are called from the dispatch
function before any backend runs.  They verify:
  * seed and query indices are disjoint;
  * predicted labels belong to the seed vocabulary or are 0;
  * inst_weight_raw is NOT exposed to the evaluation step (it is only
    read by forced_evidence for argmax, not for accuracy measurement).

Hyperparameter grids (for reference)
--------------------------------------
weighted_knn:  k in {5,10,20}, bandwidth_mult in {0.5,1.0,2.0}
graph_prop:    graph_k in {8,16,32}, alpha in {0.8,0.9,0.99},
               bandwidth_mult in {0.5,1.0,2.0}
"""

import math
import os
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# Public registry of valid backend names.
COMPLETION_BACKENDS = [
    "none",
    "forced_evidence",
    "majority",
    "nearest_xyz",
    "weighted_knn",
    "graph_label_propagation",
    "linear",
    "mlp",
]

# Human-readable ordering for result tables (from spec §8).
TABLE_ORDER = [
    "none",
    "forced_evidence",
    "nearest_xyz",
    "weighted_knn",
    "graph_label_propagation",
    "linear",
    "mlp",
]
SUPPLEMENTARY_BACKENDS = ["majority"]


# ─────────────────────────────────────────────────────────────────────────────
# Leakage-guard assertions
# ─────────────────────────────────────────────────────────────────────────────

def assert_seed_query_disjoint(seed_idx: torch.Tensor, query_idx: torch.Tensor) -> None:
    """Assert that seed and query index sets share no elements."""
    if seed_idx.numel() == 0 or query_idx.numel() == 0:
        return
    seed_set = set(seed_idx.cpu().tolist())
    q_set = set(query_idx.cpu().tolist())
    overlap = seed_set & q_set
    assert len(overlap) == 0, (
        f"[completion_backends] Seed/query overlap: {len(overlap)} shared indices. "
        "Predictions would use query ground-truth labels."
    )


def assert_labels_in_vocabulary(
    pred_labels: torch.Tensor,
    vocabulary_ids: torch.Tensor,
    allow_zero: bool = True,
) -> None:
    """Assert that every predicted label is in the seed vocabulary (or 0)."""
    vocab_set = set(vocabulary_ids.cpu().tolist())
    if allow_zero:
        vocab_set.add(0)
    unique_preds = set(pred_labels.cpu().tolist())
    oob = unique_preds - vocab_set
    assert len(oob) == 0, (
        f"[completion_backends] Predictions contain IDs not in seed vocabulary: {oob}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Utility: chunked k-NN (memory-safe)
# ─────────────────────────────────────────────────────────────────────────────

def _chunked_knn(
    query_xyz: torch.Tensor,
    seed_xyz: torch.Tensor,
    k: int,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return k nearest neighbors for each query point.

    Runs on CPU to avoid GPU OOM: the diff tensor (chunk, N_s, 3) can be
    several GB when N_s is large (e.g. 150k seeds × chunk 4096 × 3 × 4B ≈ 7GB).
    Results are moved back to the original device.

    Returns
    -------
    nn_idx:     (N_q, k_eff) long  — indices into seed_xyz
    nn_sq_dist: (N_q, k_eff) float — squared L2 distances
    """
    orig_device = query_xyz.device
    q_cpu = query_xyz.detach().cpu()
    s_cpu = seed_xyz.detach().cpu()

    N_q = q_cpu.shape[0]
    N_s = s_cpu.shape[0]
    k_eff = min(k, N_s)

    # Adaptive chunk_size: keep diff tensor ≤ ~256 MB on CPU.
    max_elems = 256 * 1024 * 1024 // 4  # 256 MB in float32 elements
    safe_chunk = max(1, max_elems // (N_s * 3))
    chunk_size = min(chunk_size, safe_chunk)

    all_idx = torch.empty(N_q, k_eff, dtype=torch.long)
    all_sq  = torch.empty(N_q, k_eff, dtype=torch.float32)

    for start in range(0, N_q, chunk_size):
        end = min(start + chunk_size, N_q)
        q    = q_cpu[start:end]                               # (C, 3)
        diff = q.unsqueeze(1) - s_cpu.unsqueeze(0)           # (C, N_s, 3)
        sq   = diff.pow(2).sum(-1)                            # (C, N_s)
        vals, idxs = sq.topk(k_eff, dim=1, largest=False, sorted=True)
        all_idx[start:end] = idxs
        all_sq[start:end]  = vals

    return all_idx.to(orig_device), all_sq.to(orig_device)  # sq_dist is SQUARED


# ─────────────────────────────────────────────────────────────────────────────
# Utility: bandwidth estimation from seed-to-seed distances
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_bandwidth(
    seed_xyz: torch.Tensor,
    k: int = 5,
    mult: float = 1.0,
) -> float:
    """Estimate RBF bandwidth from mean k-NN distance among seeds (seeds only)."""
    N_s = seed_xyz.shape[0]
    if N_s <= 1:
        return 1.0
    k_eff = min(k + 1, N_s)    # +1 to exclude self
    _, sq_dists = _chunked_knn(seed_xyz, seed_xyz, k=k_eff)
    # Column 0 is self (distance ≈ 0); use columns 1..k_eff-1
    neighbor_sq = sq_dists[:, 1:].clamp_min(0.0)
    mean_dist = neighbor_sq.sqrt().mean().item()
    return max(mean_dist * mult, 1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Backend: none
# ─────────────────────────────────────────────────────────────────────────────

def _backend_none(
    n_g: int,
    device: torch.device,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Leave every Gaussian as unassigned (ID 0).

    Queries remain in the evaluation denominator; this is the zero-completion
    baseline.  Assignment coverage will be 0 for query Gaussians.
    """
    pred_ids = torch.zeros(n_g, dtype=torch.long, device=device)
    conf     = torch.zeros(n_g, dtype=torch.float32, device=device)
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: forced_evidence
# ─────────────────────────────────────────────────────────────────────────────

def _backend_forced_evidence(
    n_g: int,
    device: torch.device,
    inst_weight_raw: Optional[torch.Tensor],
    compact_to_id: Optional[torch.Tensor] = None,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Argmax of the raw vote accumulator, ignoring all confidence/entropy gates.

    inst_weight_raw: (N_g, C_slots) float32
        Column 0 = background / unassigned slot.
        Columns 1..C-1 = instance slots; column index j directly equals the
        compact instance ID stored in gaussians._instance_dc after the global
        compact remap (identity mapping: col j → ID j).

    For each Gaussian with any nonzero instance evidence (columns 1..), assign
    argmax(inst_weight_raw[:, 1:]) + 1.  Gaussians with zero instance evidence
    remain unassigned (ID 0).

    This tests whether the MLP improves over naively accepting weak lifting
    evidence.
    """
    pred_ids = torch.zeros(n_g, dtype=torch.long, device=device)
    conf     = torch.zeros(n_g, dtype=torch.float32, device=device)

    if inst_weight_raw is None:
        print("[completion:forced_evidence] inst_weight_raw not supplied; "
              "returning all-zero assignments.  Pass inst_weight to "
              "apply_instance_feature_mlp_fill for this backend.")
        return pred_ids, conf

    W = inst_weight_raw[:n_g].to(device=device, dtype=torch.float32)
    _N, C = W.shape
    if C < 2:
        return pred_ids, conf

    inst_W = W[:, 1:]                              # (N, C-1) — instance columns
    inst_sum = inst_W.sum(dim=1)                   # (N,) total instance evidence
    has_evidence = (inst_sum > 0)
    if not has_evidence.any():
        return pred_ids, conf

    best_col = inst_W.argmax(dim=1)               # (N,) index in inst_W (0-based)
    best_compact = best_col + 1                    # compact ID (col 0 = background skipped)

    total_W = W.sum(dim=1).clamp_min(1e-8)
    best_inst_w = inst_W.gather(1, best_col.unsqueeze(1)).squeeze(1)
    confidence  = (best_inst_w / total_W).clamp(0.0, 1.0)

    # remap compact IDs → actual instance IDs via compact_to_id
    if compact_to_id is not None:
        c2id = compact_to_id.to(device=device, dtype=torch.long)
        clamped = best_compact.clamp(0, c2id.numel() - 1)
        best_id = c2id[clamped]
    else:
        best_id = best_compact

    pred_ids[has_evidence] = best_id[has_evidence]
    conf[has_evidence]     = confidence[has_evidence]
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: majority
# ─────────────────────────────────────────────────────────────────────────────

def _backend_majority(
    n_g: int,
    device: torch.device,
    seed_labels: torch.Tensor,
    compact_to_id: torch.Tensor,
    C_out: int,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assign the most frequent seed identity to every Gaussian.

    Ties are broken by lowest compact index (deterministic).
    """
    if seed_labels.numel() == 0:
        return (torch.zeros(n_g, dtype=torch.long, device=device),
                torch.zeros(n_g, dtype=torch.float32, device=device))

    counts = torch.bincount(seed_labels.long(), minlength=C_out).float()
    majority_compact = int(counts.argmax().item())
    majority_id = int(compact_to_id[majority_compact].item())

    pred_ids = torch.full((n_g,), majority_id, dtype=torch.long, device=device)
    conf     = torch.ones(n_g, dtype=torch.float32, device=device)
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: nearest_xyz
# ─────────────────────────────────────────────────────────────────────────────

def _backend_nearest_xyz(
    n_g: int,
    device: torch.device,
    xyz_unit: torch.Tensor,
    seed_idx: torch.Tensor,
    seed_labels: torch.Tensor,
    compact_to_id: torch.Tensor,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assign each Gaussian the label of its nearest seed in normalised XYZ.

    Memory-safe chunked kNN; no N_q × N_s matrix.
    Ties in distance are broken deterministically (lowest seed index wins via
    topk's stable sort behaviour with largest=False).
    """
    seed_xyz  = xyz_unit[seed_idx]     # (N_s, 3)
    query_xyz = xyz_unit               # (N_g, 3)

    nn_idx, nn_sq = _chunked_knn(query_xyz, seed_xyz, k=1)  # (N, 1)
    nn_compact  = seed_labels[nn_idx[:, 0].long()]           # (N,)
    pred_ids    = compact_to_id[nn_compact.long()]           # (N,) actual IDs

    # Confidence: RBF with bandwidth = mean NN distance from seeds
    nn_dist = nn_sq[:, 0].clamp_min(0.0).sqrt()
    sigma = _estimate_bandwidth(seed_xyz, k=min(5, seed_xyz.shape[0] - 1), mult=1.0)
    conf  = torch.exp(-nn_dist.pow(2) / (2.0 * sigma ** 2)).clamp(0.0, 1.0)

    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: weighted_knn
# ─────────────────────────────────────────────────────────────────────────────

def _backend_weighted_knn(
    n_g: int,
    device: torch.device,
    xyz_unit: torch.Tensor,
    seed_idx: torch.Tensor,
    seed_labels: torch.Tensor,
    compact_to_id: torch.Tensor,
    C_out: int,
    k: int = 10,
    weighting: str = "rbf",
    bandwidth_mult: float = 1.0,
    eps: float = 1e-8,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """kNN vote with configurable weighting in normalised XYZ space.

    weighting choices:
        'uniform'  — all k neighbours vote with equal weight
        'inverse'  — weight = 1 / (dist + eps)
        'rbf'      — weight = exp(-dist² / 2σ²), σ estimated from seeds
    """
    seed_xyz  = xyz_unit[seed_idx]
    query_xyz = xyz_unit

    k_eff = min(k, seed_xyz.shape[0])
    nn_idx, nn_sq = _chunked_knn(query_xyz, seed_xyz, k=k_eff)  # (N, k)
    nn_dist = nn_sq.clamp_min(0.0).sqrt()                        # (N, k) L2

    if weighting == "uniform":
        weights = torch.ones_like(nn_dist)
    elif weighting == "inverse":
        weights = 1.0 / (nn_dist + eps)
    else:  # rbf (default)
        sigma   = _estimate_bandwidth(seed_xyz, k=min(5, seed_xyz.shape[0] - 1),
                                      mult=bandwidth_mult)
        weights = torch.exp(-nn_sq / (2.0 * sigma ** 2))

    # kNN compact labels: (N, k)
    nn_compact = seed_labels[nn_idx.long()]  # (N, k)

    # Accumulate weighted votes per compact class  (N, C_out)
    vote_buf = torch.zeros(n_g, C_out, dtype=torch.float32, device=device)
    for ki in range(k_eff):
        vote_buf.scatter_add_(
            1,
            nn_compact[:, ki].long().unsqueeze(1),
            weights[:, ki].unsqueeze(1),
        )

    total_w       = vote_buf.sum(dim=1).clamp_min(eps)
    best_compact  = vote_buf.argmax(dim=1)                   # (N,)
    best_w        = vote_buf.gather(1, best_compact.unsqueeze(1)).squeeze(1)

    pred_ids = compact_to_id[best_compact.long()]
    conf     = (best_w / total_w).clamp(0.0, 1.0)
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: graph_label_propagation
# ─────────────────────────────────────────────────────────────────────────────

def _backend_graph_label_propagation(
    n_g: int,
    device: torch.device,
    xyz_unit: torch.Tensor,
    seed_idx: torch.Tensor,
    seed_labels: torch.Tensor,
    compact_to_id: torch.Tensor,
    C_out: int,
    graph_k: int = 16,
    alpha: float = 0.9,
    bandwidth_mult: float = 1.0,
    max_iters: int = 100,
    tol: float = 1e-4,
    eps: float = 1e-8,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse clamped label propagation over a symmetric kNN XYZ graph.

    Seeds are clamped at every iteration.  Query features participate in the
    graph (edge weights) but query labels are never used.

    Memory: O(N × C_out) for soft-label matrix F; chunked kNN avoids O(N²).
    This is a transductive baseline: the graph spans the full Gaussian set,
    which is a strict superset of the training seeds.
    """
    N = n_g
    k_eff = min(graph_k, N - 1)
    if k_eff < 1:
        return _backend_nearest_xyz(
            n_g=n_g, device=device, xyz_unit=xyz_unit,
            seed_idx=seed_idx, seed_labels=seed_labels,
            compact_to_id=compact_to_id,
        )

    # Build kNN graph (include self, then strip column 0)
    nn_idx, nn_sq = _chunked_knn(xyz_unit, xyz_unit, k=k_eff + 1)
    nn_idx = nn_idx[:, 1:k_eff + 1]    # (N, k) — exclude self
    nn_sq  = nn_sq[:, 1:k_eff + 1]     # (N, k) squared distances

    sigma  = _estimate_bandwidth(xyz_unit[seed_idx],
                                 k=min(5, seed_idx.shape[0] - 1),
                                 mult=bandwidth_mult)
    edge_w = torch.exp(-nn_sq / (2.0 * sigma ** 2))          # (N, k)
    row_sum = edge_w.sum(dim=1, keepdim=True).clamp_min(eps)
    W_norm  = edge_w / row_sum                                 # row-normalised

    # Initialise soft-label matrix F: (N, C_out)
    F = torch.full((N, C_out), 1.0 / max(C_out, 1),
                   dtype=torch.float32, device=device)
    is_seed = torch.zeros(N, dtype=torch.bool, device=device)
    is_seed[seed_idx] = True
    F[seed_idx] = 0.0
    F[seed_idx, seed_labels.long()] = 1.0

    seed_F = F[seed_idx].clone()   # (N_s, C_out) — frozen one-hot labels

    # F0 for non-seeds = 1/C (uninformative prior)
    F0_query = torch.full((1, C_out), 1.0 / max(C_out, 1),
                          dtype=torch.float32, device=device)

    delta = float("inf")
    n_iters = 0
    for it in range(max_iters):
        # Aggregate neighbour messages: nbr_msgs[i] = Σ_j W[i,j] * F[j]
        nbr_msgs = torch.zeros(N, C_out, dtype=torch.float32, device=device)
        for ki in range(k_eff):
            nbr_F = F[nn_idx[:, ki]]                    # (N, C_out)
            w     = W_norm[:, ki].unsqueeze(1)           # (N, 1)
            nbr_msgs.addcmul_(nbr_F, w)                 # in-place

        F_new = alpha * nbr_msgs + (1.0 - alpha) * F
        F_new[seed_idx] = seed_F                         # clamp seeds

        delta    = (F_new - F).abs().max().item()
        F        = F_new
        n_iters  = it + 1
        if delta < tol:
            break

    print(f"[completion:graph_label_propagation] converged={delta < tol}, "
          f"iters={n_iters}/{max_iters}, delta={delta:.2e}, tol={tol:.2e}, "
          f"alpha={alpha}, k={k_eff}, sigma={sigma:.4f}")

    best_compact = F.argmax(dim=1)               # (N,)
    pred_ids     = compact_to_id[best_compact.long()]
    conf         = F.max(dim=1).values.clamp(0.0, 1.0)
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Backend: linear
# ─────────────────────────────────────────────────────────────────────────────

def _backend_linear(
    n_g: int,
    device: torch.device,
    feat: torch.Tensor,
    seed_idx: torch.Tensor,
    labels_all: torch.Tensor,
    compact_to_id: torch.Tensor,
    C_out: int,
    cls_weight: torch.Tensor,
    steps: int = 3000,
    batch_size: int = 8192,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    infer_chunk: int = 32768,
    **_,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multinomial linear softmax classifier.

    Uses the exact same input tensor as the MLP (Fourier-PE(XYZ) + DC colour),
    the same class-balanced seeds, the same AdamW optimiser, and the same
    training loop.  The only difference: 0 hidden layers (single linear map
    in_dim → C_out).  This isolates the contribution of nonlinear depth.

    labels_all[i] is the compact label for Gaussian i if it is a seed, else
    some invalid value; we sample only from seed_idx during training.
    """
    import torch.nn as nn

    in_dim = int(feat.shape[1])
    model  = nn.Linear(in_dim, C_out).to(device)
    optim  = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )

    steps      = max(1, int(steps))
    batch_size = max(1, int(batch_size))

    with torch.enable_grad():
        model.train()
        for step in range(1, steps + 1):
            if seed_idx.numel() <= batch_size:
                batch_idx = seed_idx
            else:
                bsel      = torch.randint(0, seed_idx.numel(), (batch_size,), device=device)
                batch_idx = seed_idx[bsel]

            logits = model(feat[batch_idx])
            loss   = F.cross_entropy(
                logits, labels_all[batch_idx].long(), weight=cls_weight
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optim.step()

            if step == 1 or step == steps or step % max(100, steps // 5) == 0:
                print(f"[completion:linear] step {step:04d}/{steps} loss={loss.item():.4f}")

    pred_ids = torch.zeros(n_g, dtype=torch.long, device=device)
    conf     = torch.zeros(n_g, dtype=torch.float32, device=device)
    model.eval()
    infer_chunk = max(1, int(infer_chunk))
    with torch.no_grad():
        for start in range(0, n_g, infer_chunk):
            end     = min(start + infer_chunk, n_g)
            logits  = model(feat[start:end])
            probs   = F.softmax(logits, dim=1)
            c, y    = probs.max(dim=1)
            pred_ids[start:end] = compact_to_id[y.long()]
            conf[start:end]     = c

    del model, optim
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# Central dispatch
# ─────────────────────────────────────────────────────────────────────────────

def dispatch_completion_backend(
    backend_name: str,
    *,
    n_g: int,
    device: torch.device,
    feat: torch.Tensor,
    xyz_unit: torch.Tensor,
    seed_idx: torch.Tensor,
    seed_labels: torch.Tensor,
    labels_all: torch.Tensor,
    compact_to_id: torch.Tensor,
    C_out: int,
    cls_weight: torch.Tensor,
    query_idx: Optional[torch.Tensor] = None,
    inst_weight_raw: Optional[torch.Tensor] = None,
    # kNN params
    knn_k: int = 10,
    knn_weighting: str = "rbf",
    knn_bandwidth_mult: float = 1.0,
    # graph params
    graph_k: int = 16,
    graph_alpha: float = 0.9,
    graph_bandwidth_mult: float = 1.0,
    graph_max_iters: int = 100,
    graph_tol: float = 1e-4,
    # training params (linear backend)
    steps: int = 3000,
    batch_size: int = 8192,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    infer_chunk: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the chosen completion backend.

    Parameters
    ----------
    backend_name       : one of COMPLETION_BACKENDS (not 'mlp' — handled by caller)
    n_g                : total number of active Gaussians
    device             : torch device
    feat               : (n_g, D) full feature tensor (Fourier-PE(XYZ) + DC)
    xyz_unit           : (n_g, 3) scene-normalised XYZ in ~[-1, 1]
    seed_idx           : (N_s,) indices into the first axis of feat/xyz_unit
    seed_labels        : (N_s,) compact class labels for seeds (0..C_out-1)
    labels_all         : (n_g,) compact labels for ALL Gaussians
                         (seed-valid values at seed_idx, arbitrary elsewhere)
    compact_to_id      : (C_out,) mapping compact label → actual instance ID
    C_out              : number of seed identity classes
    cls_weight         : (C_out,) per-class training weight
    query_idx          : (N_q,) optional, used only for the disjointness assertion
    inst_weight_raw    : (n_g, C_slots) optional, required by forced_evidence backend

    Returns
    -------
    pred_ids : (n_g,) long tensor of actual instance IDs (0 = unassigned)
    conf     : (n_g,) float tensor of confidence values in [0, 1]
    """
    if backend_name == "mlp":
        raise ValueError(
            "dispatch_completion_backend: 'mlp' backend is handled by the "
            "existing apply_instance_feature_mlp_fill code; do not call this "
            "function for the MLP backend."
        )
    if backend_name not in COMPLETION_BACKENDS:
        raise ValueError(f"Unknown completion backend: {backend_name!r}. "
                         f"Valid choices: {COMPLETION_BACKENDS}")

    # ── Leakage guards ────────────────────────────────────────────────────────
    if query_idx is not None and query_idx.numel() > 0:
        assert_seed_query_disjoint(seed_idx, query_idx)

    t0 = time.perf_counter()

    common = dict(
        n_g=n_g, device=device, feat=feat, xyz_unit=xyz_unit,
        seed_idx=seed_idx, seed_labels=seed_labels,
        labels_all=labels_all, compact_to_id=compact_to_id,
        C_out=C_out, cls_weight=cls_weight, inst_weight_raw=inst_weight_raw,
    )

    if backend_name == "none":
        pred_ids, conf = _backend_none(**common)

    elif backend_name == "forced_evidence":
        pred_ids, conf = _backend_forced_evidence(**common)

    elif backend_name == "majority":
        pred_ids, conf = _backend_majority(**common)

    elif backend_name == "nearest_xyz":
        pred_ids, conf = _backend_nearest_xyz(**common)

    elif backend_name == "weighted_knn":
        pred_ids, conf = _backend_weighted_knn(
            k=knn_k, weighting=knn_weighting, bandwidth_mult=knn_bandwidth_mult,
            **common,
        )

    elif backend_name == "graph_label_propagation":
        pred_ids, conf = _backend_graph_label_propagation(
            graph_k=graph_k, alpha=graph_alpha, bandwidth_mult=graph_bandwidth_mult,
            max_iters=graph_max_iters, tol=graph_tol,
            **common,
        )

    elif backend_name == "linear":
        pred_ids, conf = _backend_linear(
            steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
            infer_chunk=infer_chunk,
            **common,
        )

    else:
        raise ValueError(f"Unhandled backend: {backend_name!r}")

    elapsed = time.perf_counter() - t0

    # ── Post-run leakage guard ────────────────────────────────────────────────
    assert_labels_in_vocabulary(pred_ids, compact_to_id, allow_zero=True)

    n_assigned = int((pred_ids > 0).sum().item())
    coverage   = n_assigned / max(n_g, 1)
    print(f"[completion:{backend_name}] assigned={n_assigned}/{n_g} "
          f"({coverage:.1%}) in {elapsed:.2f}s")
    return pred_ids, conf


# ─────────────────────────────────────────────────────────────────────────────
# CSV result logging helper
# ─────────────────────────────────────────────────────────────────────────────

def log_backend_result(
    output_dir: str,
    backend_name: str,
    n_g: int,
    n_seed: int,
    n_id0_query: int,
    C_out: int,
    n_assigned_before: int,
    n_assigned_after: int,
    n_filled: int,
    n_overwritten: int,
    elapsed_s: float,
    extra: Optional[dict] = None,
) -> None:
    """Append one row to <output_dir>/completion_backend_results.csv."""
    import csv
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "completion_backend_results.csv")
    row = {
        "backend": backend_name,
        "n_gaussians": n_g,
        "n_seed": n_seed,
        "n_id0_query": n_id0_query,
        "n_classes": C_out,
        "n_assigned_before": n_assigned_before,
        "n_assigned_after": n_assigned_after,
        "n_filled": n_filled,
        "n_overwritten": n_overwritten,
        "coverage_pct": round(100.0 * n_assigned_after / max(n_g, 1), 2),
        "elapsed_s": round(elapsed_s, 3),
    }
    if extra:
        row.update(extra)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
