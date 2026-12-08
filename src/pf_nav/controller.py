
import numpy as np

from pf_nav.geometry import wrap_angle

class GoToPointController:
    def __init__(self, k_rho, k_alpha, v_max, w_max, tol):
        self.k_rho = k_rho
        self.k_alpha = k_alpha
        self.v_max = v_max
        self.w_max = w_max
        self.tol = tol
    
    def compute(self, pose, goal):
        x, y, theta = pose
        x_g, y_g = goal[0], goal[1]

        dx = x_g - x
        dy = y_g - y
        
        rho = np.sqrt(dx**2 + dy**2)

        if rho < self.tol:
            return (0.0, 0.0, True)
        
        alpha = wrap_angle(np.arctan2(dy, dx) - theta)

        v = float(np.clip(self.k_rho * rho * np.cos(alpha), 0, self.v_max))
        w = float(np.clip(self.k_alpha * alpha, -self.w_max, self.w_max))

        return (v, w, False)


class PathFollowingController:
    """Pure-pursuit tracking for an ordered sequence of (x, y) waypoints."""

    def __init__(self, v, w_max, lookahead, tol):
        if v < 0.0 or w_max <= 0.0 or lookahead <= 0.0 or tol < 0.0:
            raise ValueError('v must be non-negative; w_max and lookahead must be positive; tol must be non-negative')
        self.v = float(v)
        self.w_max = float(w_max)
        self.lookahead = float(lookahead)
        self.tol = float(tol)
        self._path = None
        self._progress = 0.0

    def compute(self, pose, path):
        """Return (v, w, reached), advancing monotonically along the path."""
        points = np.asarray(path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            raise ValueError('path must be a non-empty sequence of (x, y) points')
        if not np.all(np.isfinite(points)):
            raise ValueError('path points must be finite')

        if self._path is None or not np.array_equal(points, self._path):
            self._path = points.copy()
            self._progress = 0.0

        x, y, theta = pose
        final_distance = float(np.hypot(points[-1, 0] - x, points[-1, 1] - y))
        if final_distance <= self.tol:
            return (0.0, 0.0, True)

        lengths = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        self._progress = max(self._progress, self._closest_progress(x, y, points, lengths, cumulative))

        target = self._point_at_distance(
            min(self._progress + self.lookahead, cumulative[-1]), points, lengths, cumulative)
        dx, dy = target[0] - x, target[1] - y
        target_distance = float(np.hypot(dx, dy))
        if target_distance <= 1e-12:
            return (0.0, 0.0, False)

        alpha = wrap_angle(np.arctan2(dy, dx) - theta)
        if np.cos(alpha) < 0.0:
            w = float(np.clip(alpha, -self.w_max, self.w_max))
            return (0.0, w, False)

        w = float(np.clip(2.0 * self.v * np.sin(alpha) / target_distance,
                          -self.w_max, self.w_max))
        return (self.v, w, False)

    def _closest_progress(self, x, y, points, lengths, cumulative):
        if len(points) == 1 or cumulative[-1] == 0.0:
            return 0.0

        best_distance_sq = float('inf')
        best_progress = self._progress
        position = np.array([x, y])
        for index, length in enumerate(lengths):
            if length == 0.0 or cumulative[index + 1] < self._progress:
                continue
            start = points[index]
            segment = points[index + 1] - start
            min_fraction = max(0.0, (self._progress - cumulative[index]) / length)
            fraction = float(np.clip(np.dot(position - start, segment) / (length * length),
                                     min_fraction, 1.0))
            projection = start + fraction * segment
            distance_sq = float(np.dot(position - projection, position - projection))
            if distance_sq < best_distance_sq:
                best_distance_sq = distance_sq
                best_progress = cumulative[index] + fraction * length
        return best_progress

    @staticmethod
    def _point_at_distance(distance, points, lengths, cumulative):
        if len(points) == 1 or distance >= cumulative[-1]:
            return points[-1]
        index = int(np.searchsorted(cumulative, distance, side='right') - 1)
        if lengths[index] == 0.0:
            return points[index + 1]
        fraction = (distance - cumulative[index]) / lengths[index]
        return points[index] + fraction * (points[index + 1] - points[index])
