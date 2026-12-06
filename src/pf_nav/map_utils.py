
import numpy as np

from scipy.ndimage import distance_transform_edt

class OccupancyMap:
    def __init__(self, info, data):
        self.res = info.resolution
        self.ox = info.origin.position.x
        self.oy = info.origin.position.y
        self.width = info.width
        self.height = info.height
        
        self.grid = np.array(data, dtype=np.int8).reshape((self.height, self.width))
        
        obst = self.grid >= 50
        
        self.free = self.grid == 0
        self.dist = distance_transform_edt(~obst) * self.res
        self.max_dist = self.dist.max()

    def world_to_grid(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        j = np.floor((x - self.ox) / self.res).astype(int)
        i = np.floor((y - self.oy) / self.res).astype(int)
        valid = (i >= 0) & (i < self.height) & (j >= 0) & (j < self.width)

        return i, j, valid

    def distance_at(self, x, y):
        i, j, valid = self.world_to_grid(x, y)
        out = np.full(i.shape, self.max_dist)
        out[valid] = self.dist[i[valid], j[valid]]

        return out

    def sample_free(self, n, rng):
        ii, jj = np.nonzero(self.free)
        k = rng.integers(0, len(ii), size=n)

        x = self.ox + (jj[k] + rng.random(n)) * self.res
        y = self.oy + (ii[k] + rng.random(n)) * self.res

        th = rng.uniform(-np.pi, np.pi, n)

        return np.column_stack([x, y, th])
