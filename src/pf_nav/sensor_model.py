
import numpy as np

class LikelihoodFieldModel:
    def __init__(self, omap, sigma, z_hit, z_rand, max_range):
        self.omap = omap
        self.sigma = sigma
        self.z_hit = z_hit
        self.z_rand = z_rand
        self.max_range = max_range

    def log_likelihood(self, P, ranges, angles, laser_offset):
        x, y, theta = P.T
        lx, ly, lth = laser_offset

        ranges = np.asarray(ranges, dtype=float)
        angles = np.asarray(angles, dtype=float)

        ok = ranges < self.max_range
        ranges = ranges[ok]
        angles = angles[ok]

        if ranges.size == 0:
            return np.zeros(P.shape[0]) 

        xl = x +  lx * np.cos(theta) - ly * np.sin(theta)
        yl = y +  lx * np.sin(theta) + ly * np.cos(theta)
        thl = theta + lth

        ang = thl[:, None] + angles[None, :]
        ex = xl[:, None] + ranges[None, :] * np.cos(ang)
        ey = yl[:, None] + ranges[None, :] * np.sin(ang)

        d = self.omap.distance_at(ex, ey)
        p = self.z_hit * np.exp(-d**2 / (2 * self.sigma**2)) + self.z_rand

        return np.log(p).sum(axis=1)

