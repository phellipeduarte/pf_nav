"""Ferramentas compartilhadas pelos testes: uma sala de teste e um laser ideal.

Sala: 4 x 3 m, células de 0,05 m, origem em (0, 0), paredes nas bordas e uma
caixa assimétrica em x 2,5..3,0 / y 1,7..2,3 (para que a pose seja única).
"""
from types import SimpleNamespace as NS

import numpy as np

from pf_nav.map_utils import OccupancyMap

RES = 0.05
W, H = 80, 60
MAX_RANGE = 5.0


def make_room():
    g = np.zeros((H, W), dtype=np.int8)
    g[0, :] = g[-1, :] = 100
    g[:, 0] = g[:, -1] = 100
    g[34:46, 50:60] = 100
    info = NS(resolution=RES, width=W, height=H,
              origin=NS(position=NS(x=0.0, y=0.0, z=0.0)))
    return OccupancyMap(info, g.ravel().tolist())


def raycast(omap, pose, angles, laser=(0.0, 0.0, 0.0), step=0.01, max_range=MAX_RANGE):
    """Distância medida por cada feixe a partir da pose (laser ideal, sem ruído).

    Anda ao longo de cada feixe em passos de `step` e para na primeira célula
    ocupada (ou ao sair do mapa). Todos os feixes de uma vez, sem laço.
    """
    x, y, th = pose
    lx, ly, lth = laser
    xl = x + lx * np.cos(th) - ly * np.sin(th)
    yl = y + lx * np.sin(th) + ly * np.cos(th)
    angles = np.asarray(angles, dtype=float)
    r = np.arange(0.0, max_range, step)                 # (S,)
    a = th + lth + angles                               # (M,)
    px = xl + r[:, None] * np.cos(a)[None, :]           # (S, M)
    py = yl + r[:, None] * np.sin(a)[None, :]
    i, j, valid = omap.world_to_grid(px, py)
    hit = ~valid
    hit[valid] = omap.grid[i[valid], j[valid]] >= 50
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), len(r))
    return np.minimum(first * step, max_range)
