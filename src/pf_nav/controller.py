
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