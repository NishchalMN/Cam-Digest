"""
2D Kalman filter for bounding box tracking.

State vector: [cx, cy, w, h, vx, vy, vw, vh]
  - (cx, cy): bounding box center
  - (w, h): bounding box width/height
  - (vx, vy, vw, vh): velocities (change per frame)

Measurement: [cx, cy, w, h] — what the detector gives us each frame.

The Kalman filter predicts where a box WILL be in the next frame based on its
velocity, then corrects that prediction when a new detection arrives.
This bridges gaps where the detector misses an object for a few frames.
"""

from __future__ import annotations

import numpy as np


class KalmanBoxTracker:
    """Kalman filter for tracking a single bounding box in cx,cy,w,h space."""

    _count = 0  # global ID counter

    def __init__(self, bbox: np.ndarray):
        """
        Initialize tracker with a detection bbox [x1, y1, x2, y2].
        Converts to [cx, cy, w, h] internally.
        """
        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count
        self.hits = 1
        self.age = 0
        self.time_since_update = 0

        # Convert x1y1x2y2 → cxcywh
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        # State: [cx, cy, w, h, vx, vy, vw, vh]
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float64)

        # State transition matrix (constant velocity model)
        # next_cx = cx + vx, next_cy = cy + vy, etc.
        self.F = np.eye(8, dtype=np.float64)
        self.F[0, 4] = 1  # cx += vx
        self.F[1, 5] = 1  # cy += vy
        self.F[2, 6] = 1  # w  += vw
        self.F[3, 7] = 1  # h  += vh

        # Measurement matrix: we observe [cx, cy, w, h], not velocities
        self.H = np.eye(4, 8, dtype=np.float64)

        # Covariance matrices
        self.P = np.eye(8, dtype=np.float64) * 10  # initial state uncertainty
        self.P[4:, 4:] *= 100  # high uncertainty on initial velocities

        self.Q = np.eye(8, dtype=np.float64) * 0.01  # process noise
        self.Q[4:, 4:] *= 0.01  # velocity process noise

        self.R = np.eye(4, dtype=np.float64)  # measurement noise

    def predict(self) -> np.ndarray:
        """Advance state by one frame and return predicted bbox [x1,y1,x2,y2]."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1

        # Clamp width/height to be positive
        self.x[2] = max(self.x[2], 1)
        self.x[3] = max(self.x[3], 1)

        return self._state_to_xyxy()

    def update(self, bbox: np.ndarray) -> None:
        """Correct state with a matched detection bbox [x1, y1, x2, y2]."""
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        z = np.array([cx, cy, w, h], dtype=np.float64)

        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update state and covariance
        y = z - self.H @ self.x  # innovation (measurement residual)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.hits += 1
        self.time_since_update = 0

    def get_state(self) -> np.ndarray:
        """Current state as [x1, y1, x2, y2]."""
        return self._state_to_xyxy()

    def _state_to_xyxy(self) -> np.ndarray:
        """Convert internal [cx, cy, w, h, ...] to [x1, y1, x2, y2]."""
        cx, cy, w, h = self.x[:4]
        return np.array(
            [
                cx - w / 2,
                cy - h / 2,
                cx + w / 2,
                cy + h / 2,
            ]
        )
