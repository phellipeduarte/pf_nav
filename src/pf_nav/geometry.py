import numpy as np

def wrap_angle(angle):
    return (np.arctan2(np.sin(angle), np.cos(angle)))

def quat_from_yaw(th):
    return (0.0, 0.0, np.sin(th / 2.0), np.cos(th / 2.0))

def yaw_from_quat(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))