"""Testes de pf_nav.sensor_model.

Mapa de teste: sala de 4 x 3 m (células de 0,05 m, origem em (0, 0)) com
paredes nas bordas e uma caixa assimétrica, para que a pose seja única.
A sala e o ray-caster ficam em sim_helpers.py.
"""
import numpy as np
import pytest

from pf_nav.sensor_model import LikelihoodFieldModel
from sim_helpers import MAX_RANGE, make_room, raycast

LASER = (0.0, 0.0, 0.0)


@pytest.fixture(scope='module')
def omap():
    return make_room()


@pytest.fixture(scope='module')
def model(omap):
    return LikelihoodFieldModel(omap, sigma=0.1, z_hit=0.9, z_rand=0.1, max_range=MAX_RANGE)

ANGLES = np.linspace(-np.pi, np.pi, 30, endpoint=False)
TRUE_POSE = (1.2, 1.0, 0.3)


@pytest.fixture(scope='module')
def scan(omap):
    return raycast(omap, TRUE_POSE, ANGLES)


# ---------------------------------------------------------- construtor ---

def test_construtor_guarda_parametros(omap):
    m = LikelihoodFieldModel(omap, 0.15, 0.8, 0.2, 4.0)
    assert m.omap is omap
    assert (m.sigma, m.z_hit, m.z_rand, m.max_range) == (0.15, 0.8, 0.2, 4.0)


# ------------------------------------------------------ formato/valores ---

def test_formato_saida(model, scan):
    P = np.tile(TRUE_POSE, (500, 1))
    out = model.log_likelihood(P, scan, ANGLES, LASER)
    assert out.shape == (500,)


def test_aceita_tuplas(model, scan):
    P = np.array([TRUE_POSE])
    a = model.log_likelihood(P, tuple(scan), tuple(ANGLES), LASER)
    b = model.log_likelihood(P, scan, ANGLES, LASER)
    assert np.allclose(a, b)


def test_feixe_em_cima_da_parede_vale_log_1(model):
    # partícula em (1, 1.5, pi) olhando para a parede esquerda (x = 0..0,05)
    # feixe de 0,975 m termina dentro da célula da parede: d = 0 -> p = 1
    P = np.array([[1.0, 1.5, np.pi]])
    out = model.log_likelihood(P, [0.975], [0.0], LASER)
    assert np.isclose(out[0], 0.0)


def test_feixe_longe_de_tudo_vale_o_piso(model):
    # ponto no meio da sala, longe de parede: p ~ z_rand
    P = np.array([[1.0, 1.5, 0.0]])
    out = model.log_likelihood(P, [0.2], [0.0], LASER)
    assert np.isclose(out[0], np.log(0.1), atol=1e-3)


def test_feixe_fora_do_mapa_vale_o_piso(model):
    P = np.array([[1.0, 1.5, np.pi]])
    out = model.log_likelihood(P, [3.0], [0.0], LASER)  # sai 2 m pela esquerda
    assert np.isclose(out[0], np.log(0.1), atol=1e-3)


def test_soma_dos_feixes(model):
    # dois feixes: um perfeito (0) e um no piso (log 0,1)
    P = np.array([[1.0, 1.5, np.pi]])
    out = model.log_likelihood(P, [0.975, 0.2], [0.0, np.pi], LASER)
    assert np.isclose(out[0], np.log(0.1), atol=1e-3)


def test_sem_underflow_com_particula_pessima(model, scan):
    # 30 feixes todos ruins: tem que dar um número finito, não -inf
    P = np.array([[2.0, 1.5, 0.0]])
    out = model.log_likelihood(P, np.full(30, 0.1), ANGLES, LASER)
    assert np.isfinite(out).all()
    assert out[0] >= 30 * np.log(0.1) - 1e-9


# --------------------------------------- o que importa: ranking das poses ---

@pytest.mark.parametrize('dx, dy, dth', [
    (0.5, 0.0, 0.0),     # o teste da "Ordem de implementação" do roadmap
    (-0.5, 0.0, 0.0),
    (0.0, 0.5, 0.0),
    (0.0, -0.3, 0.0),
    (0.0, 0.0, 0.3),
    (0.0, 0.0, -0.3),
    (0.2, 0.2, 0.15),
])
def test_pose_certa_ganha_da_deslocada(model, scan, dx, dy, dth):
    x, y, th = TRUE_POSE
    P = np.array([TRUE_POSE, (x + dx, y + dy, th + dth)])
    out = model.log_likelihood(P, scan, ANGLES, LASER)
    assert out[0] > out[1]


def test_pose_certa_eh_a_melhor_da_vizinhanca(model, scan):
    x, y, th = TRUE_POSE
    cand = [(x + a, y + b, th + c)
            for a in (-0.2, -0.1, 0.0, 0.1, 0.2)
            for b in (-0.2, -0.1, 0.0, 0.1, 0.2)
            for c in (-0.2, 0.0, 0.2)]
    P = np.array(cand)
    out = model.log_likelihood(P, scan, ANGLES, LASER)
    melhor = P[np.argmax(out)]
    assert np.allclose(melhor, TRUE_POSE)


def test_offset_do_laser_faz_diferenca(omap, model):
    # scan gerado com laser 0,2 m à frente e girado 0,1 rad
    laser = (0.2, 0.0, 0.1)
    scan = raycast(omap, TRUE_POSE, ANGLES, laser=laser)
    P = np.array([TRUE_POSE])
    com = model.log_likelihood(P, scan, ANGLES, laser)
    sem = model.log_likelihood(P, scan, ANGLES, LASER)
    assert com[0] > sem[0]


# ------------------------------------------------ feixes sem eco (B0) ---

def test_ignora_feixes_no_max_range(model, scan):
    P = np.array([TRUE_POSE, (1.7, 1.0, 0.3)])
    base = model.log_likelihood(P, scan, ANGLES, LASER)
    r = np.append(scan, [MAX_RANGE, np.inf])
    a = np.append(ANGLES, [0.1, 0.2])
    com_extras = model.log_likelihood(P, r, a, LASER)
    assert np.allclose(base, com_extras)


def test_nenhum_feixe_util_da_zeros(model):
    P = np.zeros((7, 3))
    out = model.log_likelihood(P, [MAX_RANGE, np.inf], [0.0, 1.0], LASER)
    assert out.shape == (7,)
    assert np.all(out == 0.0)


def test_nao_altera_entradas(model, scan):
    P = np.array([TRUE_POSE, (1.5, 1.2, 0.0)])
    P0, s0 = P.copy(), scan.copy()
    model.log_likelihood(P, scan, ANGLES, LASER)
    assert np.array_equal(P, P0) and np.array_equal(scan, s0)
