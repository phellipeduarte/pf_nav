
import numpy as np
from pf_nav.geometry import wrap_angle

MIN_TRANS = 0.01

def odometry_delta(prev, curr):
    x0, y0, th0 = prev
    x1, y1, th1 = curr

    dx = x1 - x0
    dy = y1 - y0

    dtrans = np.sqrt(dx**2 + dy**2)

    if dtrans < MIN_TRANS:
        drot1 = 0
    else:
        drot1 = wrap_angle(np.arctan2(dy, dx) - th0)

    drot2 = wrap_angle(th1 - th0 - drot1)

    return (drot1, dtrans, drot2)


def sample_motion_odometry(P, delta, alphas, rng):
    drot1, dtrans, drot2 = delta
    a1, a2, a3, a4 = alphas

    sigma_rot1 = a1 * abs(drot1) + a2 * dtrans
    sigma_trans = a3 * dtrans + a4 *(abs(drot1) + abs(drot2))
    sigma_rot2 = a1 * abs(drot2) + a2 * dtrans

    N = P.shape[0]

    r1 = drot1  + rng.normal(0.0, sigma_rot1,  N)
    t  = dtrans + rng.normal(0.0, sigma_trans, N)
    r2 = drot2  + rng.normal(0.0, sigma_rot2,  N)

    x = P[:, 0]
    y = P[:, 1]
    th = P[:, 2]

    x_novo = x + t * np.cos(th + r1)
    y_novo = y + t * np.sin(th + r1)    
    th_novo = wrap_angle(th + r1 + r2)

    return np.column_stack([x_novo, y_novo, th_novo])