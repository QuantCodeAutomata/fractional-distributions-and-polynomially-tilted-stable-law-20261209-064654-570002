"""Two-state statistical jump model (Shu et al. [14] as cited in paper Section 7.3): clustering of feature vectors built
from past returns, with a penalty on every change of state.

The paper does not specify the features or the penalty; the choices below (exponentially weighted downside
deviation and Sortino ratio at three half-lives, squared Euclidean loss, k-means initialisation) follow the usual statistical
jump model construction.

Public signatures
-----------------
make_features(r, halflives=None) -> ndarray (n, 2 * len(halflives))   standardised features known at the close of day t
fit_jump_model(features, r, penalty, n_iter=None) -> ndarray (n,) of 0/1 labels, 1 = bear
dp_states(loss, penalty) -> ndarray                      dynamic programme minimising loss + penalty * (#switches)
partition_stats(labels) -> dict(n_bull, n_bear, n_episodes, P, pi)
calibrate_penalty(features, r, target_bear, target_episodes, penalties=None) -> dict(penalty, labels, gap)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src import config


def make_features(r: np.ndarray, halflives: tuple[float, ...] | None = None) -> np.ndarray:
    """EWM downside deviation sqrt(EWM[min(r,0)^2]) and EWM Sortino ratio (EWM mean / downside deviation) for each
    half-life, standardised."""
    halflives = halflives or config.JUMP_HALFLIVES
    s = pd.Series(np.asarray(r, dtype=float))
    cols = []
    for h in halflives:
        mean = s.ewm(halflife=h).mean().to_numpy()
        dd = np.sqrt((np.minimum(s, 0.0) ** 2).ewm(halflife=h).mean().to_numpy())
        cols.extend([dd, np.nan_to_num(mean / np.where(dd > 0, dd, np.nan))])
    x = np.column_stack(cols)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def dp_states(loss: np.ndarray, penalty: float) -> np.ndarray:
    """Viterbi-type dynamic programme for the state sequence minimising sum_t loss[t, s_t] + penalty * #{s_t != s_{t-1}}."""
    n, k = loss.shape
    cost = np.empty((n, k))
    back = np.zeros((n, k), dtype=int)
    cost[0] = loss[0]
    trans = penalty * (1.0 - np.eye(k))
    for t in range(1, n):
        cand = cost[t - 1][:, None] + trans
        back[t] = cand.argmin(axis=0)
        cost[t] = loss[t] + cand.min(axis=0)
    s = np.empty(n, dtype=int)
    s[-1] = cost[-1].argmin()
    for t in range(n - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


def fit_jump_model(features: np.ndarray, r: np.ndarray, penalty: float, n_iter: int | None = None,
                   seed: int | None = None) -> np.ndarray:
    """Alternate (i) centroids given the states and (ii) the dynamic programme given the centroids, from a k-means start;
    returns labels with 1 = bear, the state with the lower mean return."""
    n_iter = n_iter or config.JUMP_MAX_ITER
    labels = KMeans(2, n_init=10, random_state=config.SEED if seed is None else seed).fit_predict(features)
    for _ in range(n_iter):
        cent = np.vstack([features[labels == j].mean(axis=0) if np.any(labels == j) else features.mean(axis=0)
                          for j in range(2)])
        loss = ((features[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        new = dp_states(loss, penalty)
        if np.array_equal(new, labels):
            break
        labels = new
    r = np.asarray(r, dtype=float)
    bear = 0 if (labels == 0).any() and r[labels == 0].mean() < r[labels == 1].mean() else 1
    return (labels == bear).astype(int)


def partition_stats(labels: np.ndarray) -> dict[str, object]:
    """Counts, number of bear episodes (maximal runs), transition matrix P (row = bull, bear) and its stationary law."""
    lab = np.asarray(labels, dtype=int)
    n_bear = int(lab.sum())
    episodes = int(((lab[1:] == 1) & (lab[:-1] == 0)).sum() + (lab[0] == 1))
    counts = np.zeros((2, 2))
    for a, b in zip(lab[:-1], lab[1:]):
        counts[1 - a, 1 - b] += 1
    P = counts / counts.sum(axis=1, keepdims=True)
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    pi = pi / pi.sum()
    return dict(n_bull=int(len(lab) - n_bear), n_bear=n_bear, n_episodes=episodes, P=P, pi=pi)


def calibrate_penalty(features: np.ndarray, r: np.ndarray, target_bear: int, target_episodes: int,
                      penalties: np.ndarray | None = None) -> dict[str, object]:
    """Penalty from a grid minimising |n_bear - target_bear|/target_bear + |episodes - target_episodes|/target_episodes
    (the paper does not give the penalty; it prints the bear count and the number of bear episodes)."""
    penalties = config.JUMP_PENALTY_GRID if penalties is None else penalties
    best = None
    for p in penalties:
        lab = fit_jump_model(features, r, float(p))
        st = partition_stats(lab)
        gap = abs(st["n_bear"] - target_bear) / target_bear + abs(st["n_episodes"] - target_episodes) / target_episodes
        if best is None or gap < best["gap"]:
            best = dict(penalty=float(p), labels=lab, gap=gap)
    return best


def regime_labels(r: np.ndarray, target_bear: int | None = None) -> dict[str, object]:
    """Bull/bear labels of a return sample: features from past returns, penalty calibrated so that the number of bear
    days and bear episodes are closest to the printed Section 7.3 counts, then the penalised fit. Returns penalty, labels, partition stats."""
    target_bear = config.EXP10_PAPER_BEAR_N if target_bear is None else target_bear
    r = np.asarray(r, dtype=float)
    best = calibrate_penalty(make_features(r), r, target_bear, config.EXP10_PAPER_EPISODES)
    return dict(penalty=best["penalty"], labels=best["labels"], **partition_stats(best["labels"]))
