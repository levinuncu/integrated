"""ByteTrack with NumPy and LAP, without Ultralytics/PyTorch imports.

Algorithm: https://arxiv.org/abs/2110.06864 (Zhang et al.).
Input: xyxy, confidence, class. Output: xyxy, ID, confidence, class, input index.
"""

from dataclasses import dataclass

import lap
import numpy as np


def _measurement(box: np.ndarray) -> np.ndarray:
    width, height = box[2:4] - box[:2]
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, width / height, height])


def _iou(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    left = np.maximum(boxes[:, None, :2], others[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    overlap = np.maximum(right - left, 0).prod(axis=2)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    other_area = np.maximum(others[:, 2:] - others[:, :2], 0).prod(axis=1)
    return overlap / np.maximum(area[:, None] + other_area[None, :] - overlap, 1e-9)


@dataclass
class _Track:
    mean: np.ndarray
    covariance: np.ndarray
    track_id: int
    start_frame: int
    last_frame: int
    confirmed: bool
    score: float
    category: int
    index: int

    @property
    def box(self) -> np.ndarray:
        size = np.array([self.mean[2] * self.mean[3], self.mean[3]])
        return np.r_[self.mean[:2] - size / 2, self.mean[:2] + size / 2]


class ByteTracker:
    def __init__(self, track_buffer: int = 30) -> None:
        if track_buffer <= 0:
            raise ValueError("track_buffer must be positive")
        self.track_buffer = track_buffer
        self.frame_id = 0
        self._next_id = 1
        self._active: list[_Track] = []
        self._lost: list[_Track] = []
        self._motion = np.eye(8)
        self._motion[:4, 4:] = np.eye(4)

    @property
    def has_unconfirmed(self) -> bool:
        return any(not track.confirmed for track in self._active)

    def _initiate(self, row: np.ndarray, index: int) -> _Track:
        position = _measurement(row[:4])
        height = position[3]
        std = [height / 10, height / 10, 1e-2, height / 10,
               height / 16, height / 16, 1e-5, height / 16]
        track = _Track(np.r_[position, np.zeros(4)], np.diag(np.square(std)),
                       self._next_id, self.frame_id, self.frame_id, self.frame_id == 1,
                       float(row[4]), int(row[5]), index)
        self._next_id += 1
        return track

    def _predict(self, track: _Track, *, lost: bool) -> None:
        if lost:
            track.mean[7] = 0
        height = track.mean[3]
        std = [height / 20, height / 20, 1e-2, height / 20,
               height / 160, height / 160, 1e-5, height / 160]
        track.mean = self._motion @ track.mean
        track.covariance = self._motion @ track.covariance @ self._motion.T + np.diag(np.square(std))

    def _correct(self, track: _Track, row: np.ndarray, index: int) -> None:
        height = track.mean[3]
        noise = np.diag(np.square([height / 20, height / 20, 1e-1, height / 20]))
        projected = track.covariance[:4, :4] + noise
        gain = np.linalg.solve(projected, track.covariance[:, :4].T).T
        track.mean += gain @ (_measurement(row[:4]) - track.mean[:4])
        track.covariance -= gain @ projected @ gain.T
        track.score, track.category, track.index = float(row[4]), int(row[5]), index
        track.last_frame, track.confirmed = self.frame_id, True

    def _associate(self, tracks: list[_Track], rows: np.ndarray, indices: list[int], threshold: float, *, fuse: bool):
        if not tracks or not indices:
            return [], list(range(len(tracks))), list(indices)
        similarity = _iou(np.array([track.box for track in tracks]), rows[indices, :4])
        if fuse:
            similarity *= rows[indices, 4][None]
        _, assignment, reverse = lap.lapjv(1.0 - similarity, extend_cost=True, cost_limit=threshold)
        matches = [(i, indices[j]) for i, j in enumerate(assignment) if j >= 0]
        return matches, [i for i, j in enumerate(assignment) if j < 0], [indices[j] for j, i in enumerate(reverse) if i < 0]

    def update(self, rows: np.ndarray) -> np.ndarray:
        self.frame_id += 1
        valid = np.isfinite(rows).all(axis=1) & (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])
        high = np.flatnonzero(valid & (rows[:, 4] >= .25)).tolist()
        low = np.flatnonzero(valid & (rows[:, 4] > .1) & (rows[:, 4] < .25)).tolist()
        tentative = [track for track in self._active if not track.confirmed]
        confirmed = [track for track in self._active if track.confirmed]
        pool = confirmed + self._lost
        for track in confirmed:
            self._predict(track, lost=False)
        for track in self._lost:
            self._predict(track, lost=True)

        active, lost = [], []
        matches, unmatched, remaining_high = self._associate(pool, rows, high, .8, fuse=True)
        for i, j in matches:
            self._correct(pool[i], rows[j], j)
            active.append(pool[i])

        # Weak detections may maintain a track, but do not create one.
        remaining_active = [pool[i] for i in unmatched if i < len(confirmed)]
        lost.extend(pool[i] for i in unmatched if i >= len(confirmed))
        matches, unmatched, _ = self._associate(remaining_active, rows, low, .5, fuse=False)
        for i, j in matches:
            self._correct(remaining_active[i], rows[j], j)
            active.append(remaining_active[i])
        lost.extend(remaining_active[i] for i in unmatched)

        matches, _, remaining_high = self._associate(tentative, rows, remaining_high, .7, fuse=True)
        for i, j in matches:
            self._correct(tentative[i], rows[j], j)
            active.append(tentative[i])
        active.extend(self._initiate(rows[j], j) for j in remaining_high if rows[j, 4] >= .25)
        lost = [track for track in lost if self.frame_id - track.last_frame <= self.track_buffer]

        drop_active, drop_lost = set(), set()
        if active and lost:
            overlap = _iou(np.array([track.box for track in active]), np.array([track.box for track in lost]))
            for i, j in zip(*np.where(overlap > .85)):
                a, b = active[i], lost[j]
                if a.last_frame - a.start_frame > b.last_frame - b.start_frame:
                    drop_lost.add(j)
                else:
                    drop_active.add(i)
        self._active = [track for i, track in enumerate(active) if i not in drop_active]
        self._lost = [track for i, track in enumerate(lost) if i not in drop_lost]
        return np.array([
            [*track.box, track.track_id, track.score, track.category, track.index]
            for track in self._active if track.confirmed
        ], dtype=np.float32).reshape(-1, 8)
