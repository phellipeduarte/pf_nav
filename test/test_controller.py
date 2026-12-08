"""Testes de pf_nav.controller."""
import numpy as np
import pytest

from pf_nav.controller import GoToPointController, PathFollowingController

K_RHO, K_ALPHA, V_MAX, W_MAX, TOL = 0.5, 1.5, 0.4, 1.0, 0.10


@pytest.fixture
def ctrl():
    return GoToPointController(K_RHO, K_ALPHA, V_MAX, W_MAX, TOL)


ORIGEM = (0.0, 0.0, 0.0)


# ---------------------------------------------------------- construtor ---

def test_construtor_guarda_parametros(ctrl):
    assert (ctrl.k_rho, ctrl.k_alpha, ctrl.v_max, ctrl.w_max, ctrl.tol) == \
        (K_RHO, K_ALPHA, V_MAX, W_MAX, TOL)


# ------------------------------------------------- tabela da explicação ---

@pytest.mark.parametrize('goal, v, w', [
    ((2.0, 0.0), 0.4, 0.0),        # à frente: reto, saturado
    ((0.3, 0.0), 0.15, 0.0),       # perto: desacelerando
    ((0.0, 2.0), 0.0, 1.0),        # à esquerda: para e gira à esquerda
    ((0.0, -2.0), 0.0, -1.0),      # à direita: gira à direita
    ((1.0, 1.0), 0.4, 1.0),        # diagonal: anda e vira
])
def test_tabela(ctrl, goal, v, w):
    rv, rw, chegou = ctrl.compute(ORIGEM, goal)
    assert np.isclose(rv, v, atol=1e-9) and np.isclose(rw, w)
    assert chegou is False


def test_goal_atras_nao_da_re(ctrl):
    v, w, chegou = ctrl.compute(ORIGEM, (-2.0, 0.0))
    assert v == 0.0
    assert np.isclose(abs(w), W_MAX)
    assert chegou is False


def test_goal_quase_atras_gira_pelo_lado_mais_curto(ctrl):
    # goal atrás e um pouco à esquerda -> girar à esquerda (w > 0)
    _, w, _ = ctrl.compute(ORIGEM, (-2.0, 0.1))
    assert w > 0
    _, w, _ = ctrl.compute(ORIGEM, (-2.0, -0.1))
    assert w < 0


def test_dentro_da_tolerancia_chegou(ctrl):
    assert ctrl.compute(ORIGEM, (0.05, 0.0)) == (0.0, 0.0, True)
    assert ctrl.compute((3.0, 4.0, 2.0), (3.0, 4.09, 0.0))[2] is True


def test_logo_fora_da_tolerancia_ainda_nao(ctrl):
    assert ctrl.compute(ORIGEM, (0.11, 0.0))[2] is False


def test_alpha_relativo_ao_robo(ctrl):
    # robô apontando para +y
    pose = (0.0, 0.0, np.pi / 2)
    v, w, _ = ctrl.compute(pose, (0.0, 2.0))   # à frente
    assert np.isclose(v, V_MAX) and np.isclose(w, 0.0, atol=1e-9)
    v, w, _ = ctrl.compute(pose, (2.0, 0.0))   # à direita
    assert v == pytest.approx(0.0, abs=1e-9) and np.isclose(w, -W_MAX)


def test_alpha_na_emenda_pi(ctrl):
    # robô apontando para -x (theta = pi), goal à frente dele
    v, w, _ = ctrl.compute((0.0, 0.0, np.pi), (-2.0, 0.0))
    assert np.isclose(v, V_MAX) and np.isclose(w, 0.0, atol=1e-9)
    v, w, _ = ctrl.compute((0.0, 0.0, -np.pi), (-2.0, 0.0))
    assert np.isclose(v, V_MAX) and np.isclose(w, 0.0, atol=1e-9)


def test_aceita_goal_com_orientacao(ctrl):
    a = ctrl.compute(ORIGEM, (1.0, 1.0))
    b = ctrl.compute(ORIGEM, (1.0, 1.0, 2.5))
    assert a == b


def test_tipos_de_retorno(ctrl):
    v, w, chegou = ctrl.compute(ORIGEM, (1.0, 0.5))
    assert type(v) is float and type(w) is float
    assert type(chegou) is bool


@pytest.mark.parametrize('seed', range(5))
def test_sempre_dentro_dos_limites(ctrl, seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        pose = rng.uniform([-5, -5, -np.pi], [5, 5, np.pi])
        goal = rng.uniform(-5, 5, 2)
        v, w, _ = ctrl.compute(pose, goal)
        assert 0.0 <= v <= V_MAX
        assert -W_MAX <= w <= W_MAX


# ---------------------------------------------- malha fechada (simulada) ---

def simulate(ctrl, pose, goal, dt=0.1, max_steps=600):
    """Robô diferencial ideal executando os comandos até chegar."""
    x, y, th = pose
    path = [(x, y)]
    for k in range(max_steps):
        v, w, chegou = ctrl.compute((x, y, th), goal)
        if chegou:
            return True, k, np.array(path)
        x += v * np.cos(th) * dt
        y += v * np.sin(th) * dt
        th = np.arctan2(np.sin(th + w * dt), np.cos(th + w * dt))
        path.append((x, y))
    return False, max_steps, np.array(path)


@pytest.mark.parametrize('pose, goal', [
    ((0.0, 0.0, 0.0), (2.0, 1.0)),          # o goal do roadmap
    ((0.0, 0.0, 0.0), (-2.0, 0.0)),         # atrás
    ((0.0, 0.0, 0.0), (0.0, -3.0)),         # à direita
    ((1.0, 1.0, 2.5), (4.0, -2.0)),
    ((0.0, 0.0, np.pi), (3.0, 0.1)),        # atrás, cruzando ±pi
    ((0.0, 0.0, 0.0), (8.5, 0.5)),          # longe (G2 sem waypoints)
])
def test_chega_ao_goal(ctrl, pose, goal):
    ok, passos, path = simulate(ctrl, pose, goal)
    assert ok, 'não chegou em 60 s simulados'
    assert np.hypot(*(path[-1] - goal)) < TOL


def test_goal_a_frente_vai_praticamente_reto(ctrl):
    _, _, path = simulate(ctrl, (0.0, 0.0, 0.0), (3.0, 0.0))
    assert np.abs(path[:, 1]).max() < 1e-9


def test_goal_atras_gira_antes_de_andar(ctrl):
    # enquanto estiver de costas para o goal, quase não sai do lugar
    _, _, path = simulate(ctrl, (0.0, 0.0, 0.0), (-2.0, 0.0))
    assert path[:10, 0].max() < 0.05


def test_depois_de_chegar_fica_parado(ctrl):
    ok, _, path = simulate(ctrl, (0.0, 0.0, 0.0), (1.0, 0.5))
    v, w, chegou = ctrl.compute((*path[-1], 0.0), (1.0, 0.5))
    assert ok and chegou and (v, w) == (0.0, 0.0)


# ----------------------------------------------------------- pure pursuit ---

@pytest.fixture
def path_ctrl():
    return PathFollowingController(v=0.4, w_max=1.0, lookahead=1.0, tol=0.1)


def test_path_controller_tracks_interpolated_lookahead(path_ctrl):
    v, w, reached = path_ctrl.compute((0.0, 0.0, 0.0),
                                      [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
    assert (v, w, reached) == pytest.approx((0.4, 0.0, False))

    v, w, reached = path_ctrl.compute((1.5, 0.0, 0.0),
                                      [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
    assert v == pytest.approx(0.4) and w > 0.0 and reached is False


def test_path_controller_wraps_heading_error(path_ctrl):
    _, w, reached = path_ctrl.compute(
        (0.0, 0.0, np.pi - 0.1), [(0.0, 0.0), (-2.0, -0.2)])
    assert w > 0.0 and reached is False


def test_path_controller_gira_quando_alvo_esta_diretamente_atras(path_ctrl):
    v, w, reached = path_ctrl.compute(
        (0.0, 0.0, 0.0), [(0.0, 0.0), (-2.0, 0.0)])
    assert v == 0.0 and w == pytest.approx(1.0) and reached is False


def test_path_controller_stops_only_at_final_waypoint(path_ctrl):
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    assert path_ctrl.compute((2.0, 0.0, np.pi / 2), path)[2] is False
    assert path_ctrl.compute((2.05, 2.0, 0.0), path) == (0.0, 0.0, True)


@pytest.mark.parametrize('path', [[], [(0.0,)], [(np.nan, 1.0)]])
def test_path_controller_rejeita_caminho_invalido(path_ctrl, path):
    with pytest.raises(ValueError):
        path_ctrl.compute((0.0, 0.0, 0.0), path)
