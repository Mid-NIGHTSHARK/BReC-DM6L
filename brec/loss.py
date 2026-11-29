from typing import Dict, List, Tuple
import mlx.core as mx
import mlx.nn as nn

from .chunking import compute_whitespace_prior


def soft_mtp_loss(
    ntp_hidden: mx.array,
    mtp_hiddens: List[mx.array],
    lm_weight: mx.array,
    targets: mx.array,
    mtp_weight: float = 0.5,
    is_soft: bool = True,
) -> Tuple[mx.array, Dict[str, mx.array]]:
    """
    Exact Soft-MTP KL gradient-recovery objective (Jayden Teoh, arXiv:2610.38331).
      - ntp_hidden:  [B, T, D] predicting targets[:, 0:] (x[:, 1:])
      - mtp_hiddens: list of K tensors [B, T, D], head k (1..K) predicts targets[:, k:]
      - lm_weight:   [V, D] shared unembedding matrix
    When is_soft=True, routes the exact noise-free KL self-distillation gradient
    into MTP heads + trunk via straight-through augmentation of ntp_hidden, while
    keeping hard cross-entropy supervision at lm_weight.
    """
    B, T, _ = ntp_hidden.shape
    K = len(mtp_hiddens)
    if K == 0 or mtp_weight <= 0.0:
        ntp_logits = ntp_hidden @ lm_weight.T
        ntp_loss = nn.losses.cross_entropy(ntp_logits, targets, reduction="mean")
        return ntp_loss, {"ntp_loss": ntp_loss, "mtp_loss": mx.array(0.0, dtype=mx.float32)}

    ntp_hidden_aug = ntp_hidden
    head_losses = []

    for idx, h_k in enumerate(mtp_hiddens):
        k = idx + 1  # predicts k steps further ahead than NTP
        if k >= T:
            continue
        head_targets = targets[:, k:]          # [B, T - k]
        head_hidden = h_k[:, : T - k, :]       # [B, T - k, D]
        head_logits = head_hidden @ lm_weight.T
        head_loss = nn.losses.cross_entropy(head_logits, head_targets, reduction="mean")
        head_losses.append(head_loss)

        if is_soft:
            # Exact scaling so routed gradient matches 1/(K*(T-k)) scaling of MTP CE
            kl_scale = float(mtp_weight * T) / float(K * (T - k))
            delta = mx.array(kl_scale, dtype=ntp_hidden.dtype) * (
                mx.stop_gradient(head_hidden) - head_hidden
            )
            delta_padded = mx.pad(delta, [(0, 0), (k, 0), (0, 0)])
            ntp_hidden_aug = ntp_hidden_aug + delta_padded

    ntp_logits = ntp_hidden_aug @ lm_weight.T
    ntp_loss = nn.losses.cross_entropy(ntp_logits, targets, reduction="mean")
    mtp_mean = mx.mean(mx.stack(head_losses)) if head_losses else mx.array(0.0, dtype=mx.float32)
    total_lm_loss = ntp_loss + mtp_weight * mtp_mean

    return total_lm_loss, {"ntp_loss": ntp_loss, "mtp_loss": mtp_mean}


def hnet_ratio_loss(p_all: mx.array, b_all: mx.array, target_chunk_size: float) -> mx.array:
    """H-Net straight-through compression ratio regularizer targeting mean length N0."""
    N = float(target_chunk_size)
    F = mx.mean(mx.stop_gradient(b_all.astype(mx.float32)))
    G = mx.mean(p_all.astype(mx.float32))
    return (N / (N - 1.0)) * ((N - 1.0) * F * G + (1.0 - F) * (1.0 - G))


def boundary_prior_loss(logits_all: mx.array, byte_ids: mx.array) -> mx.array:
    """Annealed binary cross-entropy warm-start against whitespace/delimiter priors."""
    prior = compute_whitespace_prior(byte_ids)
    # Exclude t=0 (forced boundary)
    return nn.losses.binary_cross_entropy(
        logits_all[:, 1:], prior[:, 1:], with_logits=True, reduction="mean"
    )
