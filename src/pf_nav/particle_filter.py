
import numpy as np

from pf_nav.geometry import wrap_angle
from pf_nav.motion_model import sample_motion_odometry
from pf_nav.resampling import effective_sample_size, systematic_resample

class ParticleFilter:
    def __init__(self, n, alphas, sensor, rng, laser_offset=(0.0, 0.0, 0.0)):
        self.n = n
        self.alphas = alphas
        self.sensor = sensor
        self.rng = rng
        self.laser_offset = laser_offset

        self.P = np.zeros((self.n, 3))
        self.w = np.full(n, 1.0 / n)

    def init_gaussian(self, pose, std):
        self.P = self.rng.normal(loc=pose, scale=std, size=(self.n, 3))
        self.P[:, 2] = wrap_angle(self.P[:, 2])
        self.w = np.full(self.n, 1.0 / self.n)
        
    
    def init_uniform(self, omap):
        self.P = omap.sample_free(self.n, self.rng)
        self.w = np.full(self.n, 1.0 / self.n)
    
    def predict(self, delta):
        self.P = sample_motion_odometry(self.P, delta, self.alphas, self.rng)
    
    def update(self, ranges, angles):
        loglik = self.sensor.log_likelihood(self.P, ranges, angles, self.laser_offset)

        with np.errstate(divide='ignore'):
            logw = np.log(self.w) + loglik

        w = np.exp(logw - logw.max())
        self.w = w / w.sum()

    def resample_if_needed(self):
        neff = effective_sample_size(self.w)

        if neff < self.n / 2:
            idx = systematic_resample(self.w, self.rng)
            self.P = self.P[idx]
            self.w = np.full(self.n, 1.0 / self.n)
            return True
        
        return False

    def estimate(self):
        x = np.sum(self.w * self.P[:, 0])
        y = np.sum(self.w * self.P[:, 1])
        
        theta = np.arctan2(np.sum(self.w * np.sin(self.P[:, 2])),
                           np.sum(self.w * np.cos(self.P[:, 2])))

        return (x, y, theta)

    def spread(self):
        xh, yh, thh = self.estimate()

        sigma_x = np.sqrt(np.sum(self.w * (self.P[:, 0] - xh)**2))
        sigma_y = np.sqrt(np.sum(self.w * (self.P[:, 1] - yh)**2))

        sigma_th = np.sqrt(np.sum(self.w * wrap_angle(self.P[:, 2] - thh)**2))
        
        return (sigma_x, sigma_y, sigma_th)