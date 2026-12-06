"""Testes de pf_nav.particle_filter."""
import numpy as np
import pytest

from pf_nav.motion_model import odometry_delta
from pf_nav.particle_filter import ParticleFilter
from pf_nav.sensor_model import LikelihoodFieldModel
from sim_helpers import MAX_RANGE, make_room, raycast

ZERO = (0.0, 0.0, 0.0, 0.0)


class FakeSensor:
    """Sensor de mentira: devolve notas fixas e lembra com o que foi chamado."""

    def __init__(self, loglik):
        self.loglik = np.asarray(loglik, dtype=float)
        self.calls = []

    def log_likelihood(self, P, ranges, angles, laser_offset):
        self.calls.append((P.copy(), ranges, angles, laser_offset))
        return self.loglik


def make_pf(n=3, sensor=None, seed=0, **kw):
    return ParticleFilter(n, ZERO, sensor, np.random.default_rng(seed), **kw)


# ---------------------------------------------------------- construtor ---

def test_construtor_estado_inicial():
    pf = make_pf(500)
    assert pf.P.shape == (500, 3)
    assert pf.w.shape == (500,)
    assert np.allclose(pf.w, 1 / 500)


def test_construtor_laser_offset_padrao_e_explicito():
    assert tuple(make_pf().laser_offset) == (0.0, 0.0, 0.0)
    assert tuple(make_pf(laser_offset=(0.13, 0.0, 0.0)).laser_offset) == (0.13, 0.0, 0.0)


# ------------------------------------------------------- inicializações ---

def test_init_gaussian_estatisticas():
    pf = make_pf(5000)
    pf.init_gaussian((1.0, 2.0, 0.5), (0.2, 0.2, 0.1))
    assert pf.P.shape == (5000, 3)
    assert np.allclose(pf.P.mean(axis=0), [1.0, 2.0, 0.5], atol=0.02)
    assert np.allclose(pf.P.std(axis=0), [0.2, 0.2, 0.1], atol=0.01)


def test_init_gaussian_angulo_normalizado():
    pf = make_pf(2000)
    pf.init_gaussian((0.0, 0.0, 3.1), (0.1, 0.1, 0.2))
    assert np.all(np.abs(pf.P[:, 2]) <= np.pi)


def test_init_gaussian_reinicia_pesos():
    pf = make_pf(3)
    pf.w = np.array([0.0, 0.9, 0.1])
    pf.init_gaussian((0, 0, 0), (0.1, 0.1, 0.1))
    assert np.allclose(pf.w, 1 / 3)


def test_init_uniform_em_celulas_livres_e_pesos_reiniciados():
    omap = make_room()
    pf = make_pf(2000)
    pf.w = np.r_[1.0, np.zeros(1999)]
    pf.init_uniform(omap)
    assert pf.P.shape == (2000, 3)
    i, j, valid = omap.world_to_grid(pf.P[:, 0], pf.P[:, 1])
    assert valid.all() and omap.free[i, j].all()
    assert np.allclose(pf.w, 1 / 2000)


def test_mesma_seed_mesma_nuvem():
    a, b = make_pf(100, seed=4), make_pf(100, seed=4)
    a.init_gaussian((0, 0, 0), (0.2, 0.2, 0.1))
    b.init_gaussian((0, 0, 0), (0.2, 0.2, 0.1))
    assert np.array_equal(a.P, b.P)


# -------------------------------------------------------------- predict ---

def test_predict_sem_ruido_move_e_nao_mexe_nos_pesos():
    pf = make_pf(3)
    pf.P = np.zeros((3, 3))
    pf.w = np.array([0.2, 0.5, 0.3])
    pf.predict((0.0, 1.0, 0.0))
    assert np.allclose(pf.P, [[1, 0, 0]] * 3)
    assert np.allclose(pf.w, [0.2, 0.5, 0.3])


def test_predict_com_ruido_espalha():
    pf = ParticleFilter(1000, (0.05,) * 4, None, np.random.default_rng(0))
    pf.P = np.zeros((1000, 3))
    pf.predict((0.0, 1.0, 0.0))
    assert pf.P[:, 0].std() > 0.01


# --------------------------------------------------------------- update ---

def test_update_valores_da_explicacao():
    pf = make_pf(3, FakeSensor([-800.0, -802.0, -830.0]))
    pf.update([1.0], [0.0])
    assert np.allclose(pf.w, [0.8808, 0.1192, 0.0], atol=1e-4)
    assert np.isclose(pf.w.sum(), 1.0)
    assert np.all(np.isfinite(pf.w))


def test_update_acumula_entre_scans():
    pf = make_pf(3, FakeSensor([-800.0, -802.0, -830.0]))
    pf.update([1.0], [0.0])
    pf.update([1.0], [0.0])
    assert np.allclose(pf.w, [0.982, 0.018, 0.0], atol=1e-3)


def test_update_exemplo_A_e_B():
    # A: 0,9 depois 0,5; B: 0,1 depois 0,6 -> A tem que continuar à frente
    s = FakeSensor(np.log([0.9, 0.1]))
    pf = make_pf(2, s)
    pf.update([1.0], [0.0])
    s.loglik = np.log([0.5, 0.6])
    pf.update([1.0], [0.0])
    assert np.allclose(pf.w, [0.45, 0.06] / np.float64(0.51))


def test_update_com_peso_antigo_zero_nao_gera_nan():
    pf = make_pf(3, FakeSensor([0.0, -1.0, 0.0]))
    pf.w = np.array([0.0, 0.5, 0.5])
    pf.update([1.0], [0.0])
    assert np.all(np.isfinite(pf.w))
    assert pf.w[0] == 0.0
    assert np.isclose(pf.w.sum(), 1.0)


def test_update_nao_move_particulas_e_repassa_argumentos():
    s = FakeSensor([0.0, -1.0, -2.0])
    pf = make_pf(3, s, laser_offset=(0.13, 0.0, 0.05))
    pf.P = np.arange(9.0).reshape(3, 3)
    P0 = pf.P.copy()
    pf.update([1.0, 2.0], [0.0, 0.5])
    assert np.array_equal(pf.P, P0)
    P_rec, ranges, angles, offset = s.calls[0]
    assert np.array_equal(P_rec, P0)
    assert list(ranges) == [1.0, 2.0] and list(angles) == [0.0, 0.5]
    assert tuple(offset) == (0.13, 0.0, 0.05)


# ---------------------------------------------------- resample_if_needed ---

def test_resample_pesos_iguais_nao_reamostra():
    pf = make_pf(500)
    pf.init_gaussian((0, 0, 0), (0.2, 0.2, 0.1))
    P0 = pf.P.copy()
    assert pf.resample_if_needed() is False
    assert np.array_equal(pf.P, P0)


def test_resample_pesos_concentrados():
    pf = make_pf(3)
    pf.P = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 1.5], [9.0, 1.0, 3.0]])
    pf.w = np.array([0.0, 1.0, 0.0])
    assert pf.resample_if_needed() is True
    assert np.allclose(pf.P, [[5.0, 5.0, 1.5]] * 3)
    assert np.allclose(pf.w, 1 / 3)


def test_resample_limiar_metade():
    # 4 partículas: N_eff = 1/0,36 = 2,78 >= 2 -> não reamostra
    pf = make_pf(4)
    pf.w = np.array([0.1, 0.5, 0.1, 0.3])
    assert pf.resample_if_needed() is False
    # N_eff = 1/0,52 = 1,92 < 2 -> reamostra
    pf.w = np.array([0.0, 0.6, 0.0, 0.4])
    assert pf.resample_if_needed() is True


def test_resample_copias_sao_independentes():
    pf = make_pf(3)
    pf.P = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 1.5], [9.0, 1.0, 3.0]])
    pf.w = np.array([0.0, 1.0, 0.0])
    pf.resample_if_needed()
    pf.P[0, 0] = 99.0
    assert pf.P[1, 0] == 5.0


# --------------------------------------------------- estimate / spread ---

def test_estimate_e_spread_tabela_ABC():
    pf = make_pf(3)
    pf.P = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    pf.w = np.array([0.7, 0.2, 0.1])
    assert np.allclose(pf.estimate(), (1.6, 0.0, 0.0))
    assert np.allclose(pf.spread(), (1.2, 0.0, 0.0))


def test_estimate_angulo_na_emenda_pi():
    pf = make_pf(2)
    pf.P = np.array([[0.0, 0.0, 3.1], [0.0, 0.0, -3.1]])
    pf.w = np.array([0.5, 0.5])
    th = pf.estimate()[2]
    assert np.isclose(abs(th), np.pi)
    assert np.isclose(pf.spread()[2], np.pi - 3.1)


def test_estimate_e_spread_todas_iguais():
    pf = make_pf(4)
    pf.P = np.tile([2.0, 3.0, 0.5], (4, 1))
    assert np.allclose(pf.estimate(), (2.0, 3.0, 0.5))
    assert np.allclose(pf.spread(), (0.0, 0.0, 0.0))


def test_estimate_respeita_pesos_no_angulo():
    pf = make_pf(2)
    pf.P = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]])
    pf.w = np.array([0.75, 0.25])
    th = pf.estimate()[2]
    assert 0.0 < th < np.pi / 4  # mais perto de 0 (peso maior)


def test_estimate_spread_nao_alteram_o_filtro():
    pf = make_pf(100)
    pf.init_gaussian((1, 1, 1), (0.2, 0.2, 0.1))
    P0, w0 = pf.P.copy(), pf.w.copy()
    pf.estimate()
    pf.spread()
    assert np.array_equal(pf.P, P0) and np.array_equal(pf.w, w0)


# -------------------------------------------- ciclo completo, de verdade ---

ANGLES = np.linspace(-np.pi, np.pi, 30, endpoint=False)


def run_tracking(seed, steps=40):
    """Robô anda numa curva pela sala; o filtro começa 0,25 m errado."""
    omap = make_room()
    sensor = LikelihoodFieldModel(omap, 0.1, 0.9, 0.1, MAX_RANGE)
    pf = ParticleFilter(300, (0.05,) * 4, sensor, np.random.default_rng(seed))
    true = np.array([0.8, 0.8, 0.0])
    pf.init_gaussian((1.0, 0.65, 0.15), (0.3, 0.3, 0.2))
    spread0 = pf.spread()
    odo_noise = np.random.default_rng(100 + seed)
    errs = []
    for k in range(steps):
        w = 0.06 if k < steps // 2 else -0.02
        nxt = true + [0.05 * np.cos(true[2]), 0.05 * np.sin(true[2]), w]
        odo_curr = nxt + odo_noise.normal(0.0, 0.005, 3)  # odometria com erro
        pf.predict(odometry_delta(true, odo_curr))
        true = nxt
        pf.update(raycast(omap, true, ANGLES), ANGLES)
        pf.resample_if_needed()
        x, y, th = pf.estimate()
        errs.append(np.hypot(x - true[0], y - true[1]))
    return np.array(errs), spread0, pf.spread(), true, pf.estimate()


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
def test_ciclo_completo_converge_e_acompanha(seed):
    errs, spread0, spread_f, true, est = run_tracking(seed)
    assert errs[-10:].max() < 0.10                         # erro < 10 cm no fim
    assert abs(np.arctan2(np.sin(est[2] - true[2]),
                          np.cos(est[2] - true[2]))) < 0.1  # e θ < ~6°
    assert spread_f[0] < spread0[0] / 5                     # a nuvem encolheu
    assert spread_f[1] < spread0[1] / 5
