import numpy as np

def wrap_angle(angle):
    return (np.arctan2(np.sin(angle), np.cos(angle)))

def quat_from_yaw(th):
    return (0.0, 0.0, np.sin(th / 2.0), np.cos(th / 2.0))

def yaw_from_quat(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))

def map_to_odom(est, odom):
    """Transformação map -> odom que leva a pose da odometria até a pose estimada.

    est  = pose do robô no mapa, estimada pelo filtro (x, y, theta)
    odom = pose do robô no frame odom, segundo a odometria (x, y, theta)
    devolve (x, y, theta) de T = est ∘ odom⁻¹, ou seja, T ∘ odom = est.
    Odometria perfeita -> identidade (0, 0, 0).
    """
    xe, ye, te = est
    xo, yo, to = odom
    th = wrap_angle(te - to)
    c, s = np.cos(th), np.sin(th)
    return (float(xe - (c * xo - s * yo)), float(ye - (s * xo + c * yo)), float(th))