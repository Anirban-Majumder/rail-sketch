"""Guess what the real railway scores, from people and peaks alone, and turn the guess into thresholds to build for.

    Tc, Td, Tb = targets(people, peaks)            people_near to reach, detour and cut-off share not to exceed
    predict(people, peaks)                         raw guesses for the real railway
    peak_chance(people, peaks)                     chance of each peak counting: weights for the detour average

All constants are straight-line fits. Same input, same answer.
"""
import numpy as np
from scipy.spatial import cKDTree

# --- constants ---
DEFAULT = (0.24, 0.35, 0.22)
COEF = [(0.02973, {'o5k': 0.17057, 'r20': 0.60117}), (1.55933, {'off': 0.02252}), (0.24502, {})]  # people_near, detour, cut off
PK = [1.1094, -1.191, 1.1639, -0.8144]
# --- end constants ---


def cell_km2(Q):
    """Cells are 30 arc-seconds, so narrower than 1 km away from the equator: read their size off the grid."""
    o = np.lexsort((Q[:, 0], Q[:, 1])); x, y = Q[o, 0], Q[o, 1]; dx = np.diff(x)[np.abs(np.diff(y)) < 1e-3]
    return float(np.median(dx) * np.median(np.diff(np.unique(np.round(y, 2)))))


def city_features(people, peaks):
    Q = np.asarray(people, float); v = Q[:, 2]; tot = v.sum(); r = np.hypot(Q[:, 0], Q[:, 1])
    return dict(o5k=v[v / cell_km2(Q) >= 5000].sum() / tot,                      # share of people living at 5,000 per km2 or more
                r20=v[r < 20].sum() / tot,                                       # share within 20 km of the main station
                off=float(np.hypot(*(Q[:, :2] * v[:, None]).sum(0)) / tot))      # km from the main station to the centre of population


def peak_chance(people, peaks):
    """Chance that each peak has a real station within 2 km. Never near 0: no peak is safe to leave out."""
    Q = np.asarray(people, float); F = np.asarray(peaks, float); T = cKDTree(Q[:, :2]); v = Q[:, 2]
    pop = lambda R: np.array([v[i].sum() for i in T.query_ball_point(F, R)])
    X = np.c_[np.log(np.hypot(F[:, 0], F[:, 1]) + 2), np.log(pop(3) / 28.3), np.log(pop(6) / 113)]
    return 1 / (1 + np.exp(-(PK[0] + X @ np.array(PK[1:]))))


def predict(people, peaks):
    """Raw guesses for the real railway: people_near, detour, cut-off share."""
    f = city_features(people, peaks); return [float(a + sum(b * f[k] for k, b in w.items())) for a, w in COEF]


def rule(guess, margins):
    """Guesses, 1 row a city, to thresholds. The limits stop short of asking for more than real railways reach."""
    g = np.atleast_2d(guess); return np.column_stack([np.minimum(g[:, 0] + margins[0], .9), np.maximum(g[:, 1] - margins[1], 1.34), np.maximum(g[:, 2] - margins[2], .03)])


def targets(people, peaks, margins=DEFAULT):
    """(Tc, Td, Tb). margins = (added to people_near, taken off detour, taken off cut-off share); bigger is safer and costs track."""
    return tuple(round(float(q), 4) for q in rule(predict(people, peaks), margins)[0])

