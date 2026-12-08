"""Testes de pf_nav.geometry."""
from types import SimpleNamespace

import numpy as np
import pytest

from pf_nav.geometry import map_to_odom, quat_from_yaw, wrap_angle, yaw_from_quat


def as_msg(q):
    """Tupla (x, y, z, w) -> objeto com .x .y .z .w, imitando a mensagem do ROS."""
    return SimpleNamespace(**dict(zip('xyzw', q)))


# ----------------------------------------------------------- wrap_angle ---

@pytest.mark.parametrize('entrada, esperado', [
    (0.0, 0.0),
    (np.pi / 2, np.pi / 2),
    (3 * np.pi / 2, -np.pi / 2),
    (-3 * np.pi / 2, np.pi / 2),
    (2 * np.pi, 0.0),
    (-2 * np.pi, 0.0),
    (4 * np.pi + 0.3, 0.3),
])
def test_wrap_angle_valores(entrada, esperado):
    assert np.isclose(wrap_angle(entrada), esperado)


def test_wrap_angle_em_pi_aceita_os_dois_lados():
    # pi e -pi são o mesmo ângulo; o arredondamento decide qual sai
    for a in (np.pi, -np.pi, 7 * np.pi, -7 * np.pi):
        assert np.isclose(abs(wrap_angle(a)), np.pi)


def test_wrap_angle_sempre_no_intervalo():
    a = np.linspace(-50, 50, 10001)
    r = wrap_angle(a)
    assert np.all(r >= -np.pi) and np.all(r <= np.pi)
    # e continua sendo o mesmo ângulo
    assert np.allclose(np.sin(r), np.sin(a)) and np.allclose(np.cos(r), np.cos(a))


def test_wrap_angle_array_mantem_formato():
    a = np.array([0.0, 3 * np.pi / 2, 2 * np.pi])
    r = wrap_angle(a)
    assert r.shape == a.shape
    assert np.allclose(r, [0.0, -np.pi / 2, 0.0])


def test_wrap_angle_coluna_de_particulas():
    # uso real no filtro: P[:, 2] de um array (N, 3)
    P = np.zeros((5, 3))
    P[:, 2] = [0.0, 4.0, -4.0, 7.0, 10.0]
    r = wrap_angle(P[:, 2])
    assert r.shape == (5,)
    assert np.all(np.abs(r) <= np.pi)


# -------------------------------------------------------- quat_from_yaw ---

def test_quat_from_yaw_zero_eh_identidade():
    assert np.allclose(quat_from_yaw(0.0), (0.0, 0.0, 0.0, 1.0))


def test_quat_from_yaw_noventa_graus():
    s = np.sqrt(2) / 2
    assert np.allclose(quat_from_yaw(np.pi / 2), (0.0, 0.0, s, s))


def test_quat_from_yaw_ordem_xyzw():
    q = quat_from_yaw(1.0)
    assert len(q) == 4
    assert q[0] == 0.0 and q[1] == 0.0  # rotação só em z


@pytest.mark.parametrize('th', [-3.0, -1.0, 0.0, 0.5, 2.0, 3.1])
def test_quat_from_yaw_norma_unitaria(th):
    assert np.isclose(np.sum(np.square(quat_from_yaw(th))), 1.0)


# -------------------------------------------------------- yaw_from_quat ---

@pytest.mark.parametrize('th', [-3.1, -2.0, -1.0, 0.0, 0.5, 1.5, 2.0, 3.1])
def test_ida_e_volta(th):
    assert np.isclose(yaw_from_quat(as_msg(quat_from_yaw(th))), th)


def test_ida_e_volta_fora_do_intervalo_volta_normalizado():
    th = 3 * np.pi / 2
    assert np.isclose(yaw_from_quat(as_msg(quat_from_yaw(th))), -np.pi / 2)


def test_yaw_from_quat_sinal_oposto_mesma_rotacao():
    # q e -q representam a mesma rotação
    q = quat_from_yaw(1.2)
    menos_q = tuple(-c for c in q)
    assert np.isclose(yaw_from_quat(as_msg(menos_q)), 1.2)


def test_yaw_from_quat_com_pequena_inclinacao():
    # robô "balançando" no Gazebo: pitch de 0,05 rad e yaw de 0,8 rad.
    # Quaternion de rotação ZYX (yaw, pitch, roll=0).
    yaw, pitch = 0.8, 0.05
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    q = SimpleNamespace(x=-sy * sp, y=cy * sp, z=sy * cp, w=cy * cp)
    assert np.isclose(yaw_from_quat(q), yaw)


# --------------------------------------------------------- map_to_odom ---

def compose(a, b):
    """a ∘ b para poses 2D (x, y, theta)."""
    xa, ya, ta = a
    xb, yb, tb = b
    return (xa + np.cos(ta) * xb - np.sin(ta) * yb,
            ya + np.sin(ta) * xb + np.cos(ta) * yb,
            np.arctan2(np.sin(ta + tb), np.cos(ta + tb)))


def test_map_to_odom_odometria_perfeita_eh_identidade():
    assert np.allclose(map_to_odom((1.0, 2.0, 0.5), (1.0, 2.0, 0.5)), (0.0, 0.0, 0.0))


def test_map_to_odom_deriva_so_de_translacao():
    # odometria acha que andou 1 m a mais em x
    assert np.allclose(map_to_odom((2.0, 0.0, 0.0), (3.0, 0.0, 0.0)), (-1.0, 0.0, 0.0))


@pytest.mark.parametrize('est, odom', [
    ((2.0, 1.0, 0.3), (2.5, 0.4, -0.2)),
    ((-1.0, 9.0, 3.1), (0.5, 8.0, -3.0)),      # cruzando ±pi
    ((8.5, 0.5, -1.0), (7.0, 2.0, 1.2)),
])
def test_map_to_odom_composto_com_a_odometria_da_a_estimativa(est, odom):
    T = map_to_odom(est, odom)
    r = compose(T, odom)
    assert np.allclose(r[:2], est[:2])
    assert np.isclose(np.cos(r[2]), np.cos(est[2])) and np.isclose(np.sin(r[2]), np.sin(est[2]))
