from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def cosine_similarity_matrix(embeddings: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2D array-like object")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normalized = matrix / norms
    return normalized @ normalized.T


def softmax_weights(scores: np.ndarray, temperature: float = 1.0, mask_self: bool = False) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    values = np.asarray(scores, dtype=np.float64) / temperature
    if mask_self:
        values = values.copy()
        np.fill_diagonal(values, -np.inf)
    finite = np.isfinite(values)
    row_max = np.where(finite.any(axis=1), np.nanmax(np.where(finite, values, np.nan), axis=1), 0.0)
    shifted = values - row_max[:, None]
    exp = np.where(np.isfinite(shifted), np.exp(shifted), 0.0)
    denom = exp.sum(axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return exp / denom


def spo_advantages(
    rewards: Sequence[float],
    trajectory_embeddings: Sequence[Sequence[float]],
    temperature: float = 1.0,
    mask_self: bool = False,
    normalize: bool = True,
) -> dict[str, list[float]]:
    """Compute SPO-style advantages from trajectory rewards.

    This implements the reusable part of Similarity-based Policy Optimization:

    advantage_i = reward_i - sum_j softmax(sim(i, j)) * reward_j

    The caller can plug these advantages into a GRPO/PPO-style loss.
    """

    reward_array = np.asarray(rewards, dtype=np.float64)
    if reward_array.ndim != 1:
        raise ValueError("rewards must be a 1D sequence")
    if len(reward_array) == 0:
        return {"advantages": [], "baselines": []}
    sim = cosine_similarity_matrix(trajectory_embeddings)
    if sim.shape[0] != len(reward_array):
        raise ValueError("number of rewards must match number of embeddings")
    weights = softmax_weights(sim, temperature=temperature, mask_self=mask_self)
    baselines = weights @ reward_array
    advantages = reward_array - baselines
    if normalize and len(advantages) > 1:
        std = float(np.std(advantages))
        if std > 1e-12 and math.isfinite(std):
            advantages = (advantages - float(np.mean(advantages))) / std
    return {
        "advantages": advantages.astype(float).tolist(),
        "baselines": baselines.astype(float).tolist(),
    }
