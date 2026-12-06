"""Testes de pf_nav.motion_model."""
import numpy as np
import pytest

from pf_nav.motion_model import odometry_delta, sample_motion_odometry

ZERO = (0.0, 0.0, 0.0, 0.0)


# ------------------------------------------------------ odometry_delta ---

@pytest.mark.parametrize('prev, curr, esperado', [
    ((1, 1, 0), (2, 2, np.pi / 2), (np.pi / 4, np.sqrt(2), np.pi / 4)),
    ((0, 0, 0), (1, 0, 0), (0, 1, 0)),                    # reto para frente
    ((0, 0, np.pi / 2), (0, 1, np.pi / 2), (0, 1, 0)),    # reto, virado p/ +y
    ((0, 0, 0), (0, 0, np.pi / 2), (0, 0, np.pi / 2)),    # giro parado
    ((0, 0, 3.0), (0, 0, -3.0), (0, 0, 2 * np.pi - 6.0)),  # cruzando ±pi
    ((0, 0, 0), (0, 1, 0), (np.pi / 2, 1, -np.pi / 2)),   # andou de lado
])
def test_odometry_delta_tabela(prev, curr, esperado):
    assert np.allclose(odometry_delta(prev, curr), esperado)


def test_odometry_delta_ordem_rot1_trans_rot2():
    d = odometry_delta((0, 0, 0), (2, 0, 0.5))
    assert len(d) == 3
    assert np.isclose(d[1], 2.0)  # o do meio é a translação


def test_odometry_delta_tremido_no_giro_parado():
    # 0,1 mm de ruído não pode virar um giro falso de ~174°
    d = odometry_delta((0, 0, 0), (-0.0001, 0.00001, np.pi / 2))
    assert np.isclose(d[0], 0.0)
    assert np.isclose(d[2], np.pi / 2)


def test_odometry_delta_mesmo_movimento_em_frames_diferentes():
    # "andar 1 m para frente" dá o mesmo delta em qualquer orientação
    a = odometry_delta((0, 0, 0), (1, 0, 0))
    b = odometry_delta((3, -2, 2.0), (3 + np.cos(2.0), -2 + np.sin(2.0), 2.0))
    assert np.allclose(a, b)


def test_odometry_delta_marcha_a_re():
    # ré: o modelo representa como "gira 180°, anda, gira 180°"
    # (o importante é a volta bater; ver test_ida_e_volta)
    d = odometry_delta((0, 0, 0), (-1, 0, 0))
    assert np.isclose(d[1], 1.0)
    assert np.isclose(abs(d[0]), np.pi)


def test_odometry_delta_aceita_arrays():
    d = odometry_delta(np.array([1.0, 1.0, 0.0]), np.array([2.0, 2.0, np.pi / 2]))
    assert np.allclose(d, (np.pi / 4, np.sqrt(2), np.pi / 4))


# ---------------------------------------------- sample_motion_odometry ---

def test_sem_ruido_exemplo_da_explicacao():
    P = np.array([[0.0, 0.0, 0.0],
                  [5.0, 5.0, np.pi / 2]])
    delta = (np.pi / 4, np.sqrt(2), np.pi / 4)
    Q = sample_motion_odometry(P, delta, ZERO, np.random.default_rng(0))
    assert np.allclose(Q[0], [1.0, 1.0, np.pi / 2])
    assert np.allclose(Q[1, :2], [4.0, 6.0])
    assert np.isclose(abs(Q[1, 2]), np.pi)  # pi ou -pi


@pytest.mark.parametrize('prev, curr', [
    ((0, 0, 0), (1, 0, 0)),
    ((1, 1, 0), (2, 2, np.pi / 2)),
    ((0.3, -1.2, 2.5), (0.1, -0.9, -2.9)),   # cruza ±pi
    ((2, 2, 1.0), (2, 2, -1.5)),              # giro parado
    ((0, 0, 0), (-0.5, 0.0, 0.0)),            # ré
    ((-3, 4, -2.0), (-2.2, 3.1, -0.4)),
])
def test_ida_e_volta(prev, curr):
    # alphas = 0: aplicar o delta numa partícula em prev leva a curr
    P = np.array([prev], dtype=float)
    delta = odometry_delta(prev, curr)
    Q = sample_motion_odometry(P, delta, ZERO, np.random.default_rng(0))
    assert np.allclose(Q[0, :2], curr[:2])
    assert np.isclose(np.cos(Q[0, 2]), np.cos(curr[2]))
    assert np.isclose(np.sin(Q[0, 2]), np.sin(curr[2]))


def test_formato_de_saida():
    P = np.zeros((500, 3))
    Q = sample_motion_odometry(P, (0.1, 0.5, 0.1), (0.05,) * 4, np.random.default_rng(0))
    assert Q.shape == (500, 3)


def test_nao_altera_P_original():
    P = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]])
    copia = P.copy()
    sample_motion_odometry(P, (0.3, 1.0, -0.2), (0.05,) * 4, np.random.default_rng(0))
    assert np.array_equal(P, copia)


def test_com_ruido_cada_particula_recebe_o_seu():
    # o erro clássico: sortear 1 número só e a nuvem não se espalha
    P = np.zeros((1000, 3))
    Q = sample_motion_odometry(P, (0.0, 1.0, 0.0), (0.05,) * 4, np.random.default_rng(0))
    assert Q[:, 0].std() > 0
    assert Q[:, 1].std() > 0
    assert Q[:, 2].std() > 0


def test_com_ruido_media_e_espalhamento():
    # delta = andar 1 m reto: sigma_trans = a3*1 = 0,05; sigma_rot = a2*1 = 0,05
    P = np.zeros((20000, 3))
    Q = sample_motion_odometry(P, (0.0, 1.0, 0.0), (0.05,) * 4, np.random.default_rng(0))
    assert np.isclose(Q[:, 0].mean(), 1.0, atol=0.01)
    assert np.isclose(Q[:, 1].mean(), 0.0, atol=0.01)
    assert np.isclose(Q[:, 0].std(), 0.05, atol=0.005)


def test_ruido_cresce_com_o_movimento():
    rng = np.random.default_rng(0)
    P = np.zeros((5000, 3))
    curto = sample_motion_odometry(P, (0.0, 0.1, 0.0), (0.05,) * 4, rng)
    longo = sample_motion_odometry(P, (0.0, 2.0, 0.0), (0.05,) * 4, rng)
    assert longo[:, 0].std() > 5 * curto[:, 0].std()


def test_giro_negativo_nao_quebra():
    # sem abs() o sigma ficaria negativo e rng.normal daria ValueError
    P = np.zeros((10, 3))
    Q = sample_motion_odometry(P, (-0.5, 0.2, -0.3), (0.05,) * 4, np.random.default_rng(0))
    assert Q.shape == (10, 3)


def test_angulos_continuam_normalizados():
    P = np.zeros((2000, 3))
    P[:, 2] = 3.1
    Q = sample_motion_odometry(P, (0.2, 0.5, 0.2), (0.1,) * 4, np.random.default_rng(0))
    assert np.all(np.abs(Q[:, 2]) <= np.pi)


def test_mesma_seed_mesmo_resultado():
    P = np.zeros((100, 3))
    args = ((0.1, 0.5, 0.1), (0.05,) * 4)
    a = sample_motion_odometry(P, *args, np.random.default_rng(3))
    b = sample_motion_odometry(P, *args, np.random.default_rng(3))
    assert np.array_equal(a, b)
