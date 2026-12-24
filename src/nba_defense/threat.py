"""Threat = ball access x shot value, both functions of the ten positions and the ball.

Access  A_k = P(offender k has the ball 1.5 s from now). Gradient-boosted trees score each offender
        (binary log-loss, "does he have it?"); the scores are raised to a calibration power and divided
        by their sum over the five offenders, so they sum to 1. The current handler is one of the five.
        Monotone constraint: more lane openness or own openness can never lower a player's raw score.
        A conditional logit (ten features) is kept as the simple baseline.
Value   V_k = P(make | distance, openness) x points (2 or 3, from location); logistic regression.
        Shots only: fouls, turnovers and drives are not modelled.
Threat  T_k = A_k V_k; team threat = sum over k.
The same feature code is used for training and for counterfactual defender positions.
Coordinates are normalised so the offense attacks HOOP_RIGHT.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .possessions import HOOP_RIGHT

LANE_CAP, OPEN_CAP, SHOT_OPEN_CAP = 10.0, 15.0, 10.0   # feet; more space than this counts the same
MAX_SHOT_FT = 35.0                                     # longer shots (heaves) are not used in training

ACCESS_NAMES = ["holder", "holder*open", "holder*dist_hoop", "holder*speed_to_hoop",
                "dist_ball", "dist_ball^2", "lane_open", "own_open", "dist_hoop", "speed_to_hoop"]
VALUE_NAMES = ["const", "dist", "dist>2", "dist>4", "dist>7", "dist>10", "dist>22", "three",
               "open", "open*near10", "open*near5", "open*three", "open>4ft*near10"]   # shape chosen on December


def access_features(is_holder, dist_ball, lane_open, own_open, dist_hoop, speed_to_hoop):
    h = np.asarray(is_holder, float); o = 1 - h
    lane = np.log1p(np.minimum(np.nan_to_num(lane_open), LANE_CAP))
    own = np.log1p(np.minimum(own_open, OPEN_CAP))
    db, dh, sp = np.asarray(dist_ball) / 10, np.asarray(dist_hoop) / 10, np.clip(speed_to_hoop, -25, 25) / 10
    return np.stack([h, h * own, h * dh, h * sp, o * db, o * db**2, o * lane, o * own, o * dh, o * sp], -1)


def value_features(dist_hoop, open_ft, three):
    d = np.asarray(dist_hoop, float); th = np.asarray(three, float)
    op = np.log1p(np.minimum(open_ft, SHOT_OPEN_CAP))
    n10, n5 = np.clip(1 - d / 10, 0, 1), np.clip(1 - d / 5, 0, 1)
    hinges = [np.maximum(d - k, 0) / 10 for k in (2, 4, 7, 10, 22)]
    return np.stack([np.ones_like(d), d / 10, *hinges, th, op, op * n10, op * n5, op * th,
                     np.maximum(op - np.log(5), 0) * n10], -1)


def is_three(xy):
    """Three-point territory: 23.75 ft arc, straight lines 3 ft from the sidelines in the corners."""
    xy = np.asarray(xy); d = np.linalg.norm(xy - HOOP_RIGHT, axis=-1)
    corner = ((xy[..., 1] < 3) | (xy[..., 1] > 47)) & (xy[..., 0] > 80)
    return (d > 23.75) | corner


def lane_open(O, D, B):
    """Nearest defender to the segment ball -> offender. O (...,5,2), D (...,5,2), B (...,2) -> (...,5)."""
    a = B[..., None, None, :]; ab = O[..., :, None, :] - a; ap = D[..., None, :, :] - a
    L = (ab**2).sum(-1)
    t = np.clip((ap * ab).sum(-1) / np.maximum(L, 1e-9), 0, 1)
    return np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(-1)


def nearest_def(O, D):
    return np.linalg.norm(O[..., :, None, :] - D[..., None, :, :], axis=-1).min(-1)


TREE_NAMES = ["is_holder", "dist_ball", "lane_open", "own_open", "dist_hoop", "speed_to_hoop", "x", "y",
              "rank_dist_ball", "rank_dist_hoop", "rank_speed", "holder_dist_hoop", "holder_speed", "holder_x", "holder_y"]
MONOTONE = [0, 0, 1, 1] + [0] * 11


def access_tree_features(is_holder, dist_ball, lane, own, dist_hoop, speed, x, y):
    """All inputs (n, 5) -> (n, 5, 15). Only lane and own depend on the defenders."""
    h = np.asarray(is_holder, bool); hh = h.argmax(1); i = np.arange(len(h))
    lane = np.where(h, 0, np.minimum(np.nan_to_num(lane), LANE_CAP)); own = np.minimum(own, OPEN_CAP)
    def rank(f):                                      # among the four players without the ball; holder = -1
        f = np.where(h, np.inf, f)
        return np.where(h, -1, (f[:, :, None] > f[:, None, :]).sum(-1))
    hold = [np.repeat(c[i, hh][:, None], 5, 1) for c in (dist_hoop, speed, x, y)]
    return np.stack([h * 1.0, dist_ball, lane, own, dist_hoop, speed, x, y, rank(dist_ball), rank(dist_hoop),
                     rank(-speed), *hold], -1).astype(np.float32)


class ThreatModel:
    def __init__(self, trees, power, value_coef):
        self.trees, self.power, self.v = trees, float(power), np.asarray(value_coef, float)

    @classmethod
    def load(cls, folder: Path):
        s = json.loads((Path(folder) / "threat_model.json").read_text())
        return cls(joblib.load(Path(folder) / "access_trees.joblib"), s["access"]["power"], s["value"]["coef"])

    def access_from_features(self, X):
        q = self.trees.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(-1, 5) ** self.power
        return q / q.sum(1, keepdims=True)

    def access(self, O, D, B, holder, speed_to_hoop):
        """O, D (n,5,2), B (n,2), holder (n,) slot index, speed_to_hoop (n,5)."""
        h = np.arange(5) == np.asarray(holder)[:, None]
        return self.access_from_features(access_tree_features(
            h, np.linalg.norm(O - B[:, None], axis=-1), lane_open(O, D, B), nearest_def(O, D),
            np.linalg.norm(O - HOOP_RIGHT, axis=-1), speed_to_hoop, O[..., 0], O[..., 1]))

    def value(self, O, D):
        th = is_three(O)
        X = value_features(np.linalg.norm(O - HOOP_RIGHT, axis=-1), nearest_def(O, D), th)
        return np.where(th, 3, 2) / (1 + np.exp(-(X @ self.v)))

    def threat(self, O, D, B, holder, speed_to_hoop):
        A, V = self.access(O, D, B, holder, speed_to_hoop), self.value(O, D)
        return A, V, A * V
