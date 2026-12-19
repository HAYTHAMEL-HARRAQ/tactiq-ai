"""Team identification from jersey colours, with no labels.

Each player's shirt colour is read from the torso band of their box (pitch-green pixels
masked out) in the Lab colour space, where distances match how different colours look.
k-means then finds the two kits:

* three clusters when there are enough samples, so referees (and anyone else in a third
  colour) fall into their own small cluster; the two biggest clusters are the teams;
* team 0 is always the lighter kit, so the split is stable from run to run;
* each track gets the team it was given most often over all its frames (a vote), so one bad
  crop does not flip a player.

Goalkeepers wear their own colours. When the detector labels them (the football models do),
they stay out of the colour split, and `assign_goalkeepers` puts each one in the team whose
own half they stand in, once positions on the pitch are known.

This builds on BALDCRO's `vision.TeamClassifier`; the kit colours (`kit_hex`) and the
goalkeeper step are new.
"""

from __future__ import annotations

import numpy as np


def _grass_mask(bgr: np.ndarray) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 60)


def on_pitch(frame: np.ndarray, xyxy: np.ndarray, min_grass: float = 0.3) -> np.ndarray:
    """True for boxes standing on grass.

    Looks at a strip just under each box's bottom edge. Players stand on the pitch;
    stewards, photographers and fans behind the advertising boards do not, so their
    strip is boards, track or stand. Boxes touching the bottom of the frame are kept.
    """
    keep = np.ones(len(xyxy), dtype=bool)
    if min_grass <= 0:
        return keep
    height, width = frame.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(xyxy.astype(int)):
        h, w = y2 - y1, x2 - x1
        top, bottom = max(y2 - int(0.05 * h), 0), min(y2 + max(int(0.12 * h), 3), height)
        left, right = max(x1 + w // 10, 0), min(x2 - w // 10, width)
        if bottom - top < 2 or right <= left or y2 >= height - 2:
            continue
        keep[i] = _grass_mask(frame[top:bottom, left:right]).mean() >= min_grass
    return keep


def overlapping(xyxy: np.ndarray, band=(0.15, 0.5)) -> np.ndarray:
    """True for boxes whose shirt band is partly covered by another person's box: the colour of
    such a crop mixes two kits, so it is left out of the team split."""
    b = np.asarray(xyxy, float).reshape(-1, 4)
    out = np.zeros(len(b), bool)
    if len(b) < 2:
        return out
    h = b[:, 3] - b[:, 1]
    w = b[:, 2] - b[:, 0]
    tx1, tx2 = b[:, 0] + w / 4, b[:, 2] - w / 4
    ty1, ty2 = b[:, 1] + band[0] * h, b[:, 1] + band[1] * h
    area = np.maximum((tx2 - tx1) * (ty2 - ty1), 1e-6)
    for i in range(len(b)):
        ix = np.clip(np.minimum(tx2[i], b[:, 2]) - np.maximum(tx1[i], b[:, 0]), 0, None)
        iy = np.clip(np.minimum(ty2[i], b[:, 3]) - np.maximum(ty1[i], b[:, 1]), 0, None)
        cover = ix * iy / area[i]
        cover[i] = 0
        out[i] = cover.max() > 0.15
    return out


def torso_colour(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Main Lab colour of a player's shirt, ignoring pitch-green pixels.

    Takes the band from 15% to 50% of the box height and the middle half of its width,
    where the shirt is in a broadcast shot. The median colour, not the mean, so the number,
    skin and shadows pull it less (tried on a broadcast clip: the median beat the mean, and the
    bigger of two k-means colour groups did worse than both). Returns None when too little is left.
    """
    import cv2

    x1, y1, x2, y2 = xyxy.astype(int)
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    crop = frame[
        max(y1 + int(0.15 * h), 0) : max(y1 + int(0.5 * h), 0), max(x1 + w // 4, 0) : max(x2 - w // 4, 0)
    ]
    if crop.size == 0:
        return None
    grass = _grass_mask(crop)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    keep = lab[~grass]
    if len(keep) < 8:
        return None
    return np.median(keep, axis=0)


class KMeans:
    """Plain k-means (k-means++ starts, best of `n_init` runs), enough for a few hundred shirt colours.

    It stands in for scikit-learn's KMeans, which costs about 90 MB of memory to import, too much for a
    512 MB free server. Same fields: `labels_`, `cluster_centers_`, `predict`.
    """

    def __init__(self, n_clusters: int, n_init: int = 10, random_state: int = 0, max_iter: int = 300):
        self.n_clusters, self.n_init, self.max_iter = n_clusters, n_init, max_iter
        self.rng = np.random.default_rng(random_state)

    def _start(self, x: np.ndarray) -> np.ndarray:
        centres = [x[self.rng.integers(len(x))]]
        for _ in range(1, self.n_clusters):
            d = np.min(((x[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            p = d / d.sum() if d.sum() > 0 else None
            centres.append(x[self.rng.choice(len(x), p=p)])
        return np.array(centres, float)

    def _assign(self, x: np.ndarray, centres: np.ndarray) -> np.ndarray:
        return ((x[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)

    def fit(self, x) -> "KMeans":
        x = np.asarray(x, float)
        best = None
        for _ in range(self.n_init):
            centres = self._start(x)
            for _ in range(self.max_iter):
                labels = self._assign(x, centres)
                moved = np.array([x[labels == c].mean(0) if np.any(labels == c) else centres[c] for c in range(len(centres))])
                done = np.allclose(moved, centres, atol=1e-4)
                centres = moved
                if done:
                    break
            labels = self._assign(x, centres)
            inertia = float(((x - centres[labels]) ** 2).sum())
            if best is None or inertia < best[0]:
                best = (inertia, centres, labels)
        _, self.cluster_centers_, self.labels_ = best
        return self

    def predict(self, x) -> np.ndarray:
        return self._assign(np.asarray(x, float), self.cluster_centers_)


class TeamClassifier:
    """Two-team split from shirt colours, no labels needed.

    k-means with three clusters, so referees and goalkeepers can fall into their own
    cluster; the two biggest clusters are the teams and the rest is "unassigned" (2). When the
    detector labels referees and goalkeepers itself, they never reach the split, so two
    clusters are used (`clusters=2`): a third would only cut one team in two.
    """

    # lightness counts for less than hue: shade and floodlights change L far more than the kit does
    WEIGHT = np.array([0.6, 1.0, 1.0])

    def __init__(self, seed: int = 0, clusters: int = 3):
        self.seed = seed
        self.clusters = clusters
        self.model = None
        self.team_of_cluster: dict[int, int] = {}

    def fit(self, colours: np.ndarray) -> TeamClassifier:
        colours = np.asarray(colours, float) * self.WEIGHT
        k = self.clusters if len(colours) >= 30 else 2
        self.model = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(colours)
        sizes = np.bincount(self.model.labels_, minlength=k)
        order = np.argsort(-sizes)
        # team 0 is the lighter shirt, so the colours are stable from run to run
        teams = sorted(order[:2], key=lambda c: -self.model.cluster_centers_[c][0])
        self.team_of_cluster = {int(c): i for i, c in enumerate(teams)}
        return self

    def predict(self, colours: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit the classifier first")
        clusters = self.model.predict(np.asarray(colours, float) * self.WEIGHT)
        return np.array([self.team_of_cluster.get(int(c), 2) for c in clusters])

    def kit_gap(self, colours: np.ndarray) -> float:
        """How far a track's shirt sits from both team kits: for each crop, the distance to the
        nearer kit (weighted Lab), then the median over the track. A referee wears a colour apart
        from both teams, so his gap stays large over his whole track, even when one kit is close
        to his (black against navy), where a single frame or the track's mean colour would not tell."""
        team_c = sorted(self.team_of_cluster, key=lambda c: self.team_of_cluster[c])
        cent = self.model.cluster_centers_[team_c]
        x = np.asarray(colours, float).reshape(-1, 3) * self.WEIGHT
        return float(np.median(np.sqrt(((x[:, None, :] - cent[None]) ** 2).sum(-1)).min(1)))

    def nearest_team(self, colours: np.ndarray) -> np.ndarray:
        """0 or 1 for each colour: the nearer of the two team kits, never "unassigned"."""
        if self.model is None:
            raise RuntimeError("fit the classifier first")
        x = np.asarray(colours, float).reshape(-1, 3) * self.WEIGHT
        team_c = sorted(self.team_of_cluster, key=lambda c: self.team_of_cluster[c])
        cent = self.model.cluster_centers_[team_c]
        return ((x[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)

    def kit_hex(self) -> dict[int, str]:
        """The mean shirt colour of each team, as #rrggbb, for the dashboard and the report."""
        if self.model is None:
            return {}
        out = {}
        for cluster, team in self.team_of_cluster.items():
            out[team] = lab_to_hex(self.model.cluster_centers_[cluster] / self.WEIGHT)
        return out


def lab_to_hex(lab) -> str:
    """OpenCV 8-bit Lab (L, a, b in 0..255) to #rrggbb."""
    import cv2

    px = np.clip(np.asarray(lab, float), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def assign_goalkeepers(positions, keeper_ids, length: float = 105.0) -> dict[int, int]:
    """Team of each goalkeeper track: the team whose players stand, on average, nearer to the
    keeper's end of the pitch.

    `positions` has columns track_id, team, x (metres). Keeper tracks have team -1 or 2.
    """
    import pandas as pd

    pos = pd.DataFrame(positions)
    field = pos[pos["team"].isin([0, 1])]
    if field.empty:
        return {}
    centre = field.groupby("team")["x"].mean()
    if len(centre) < 2:
        return {}
    out = {}
    for tid in keeper_ids:
        k = pos.loc[pos["track_id"] == tid, "x"]
        if k.empty:
            continue
        kx = float(k.mean())
        # a keeper defends the end nearest to them; their own team is the one deeper on that side
        own = int((centre - kx).abs().idxmin())
        out[int(tid)] = own
    return out
