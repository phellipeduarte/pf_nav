"""Testes de pf_nav.map_utils.

Mapa de teste (4 colunas x 3 linhas, células de 0,5 m, origem em (-1,0; -0,5)):

              j=0   j=1   j=2   j=3
        i=2 [   0,    0,    0,  100 ]   y de +0,5 a +1,0
        i=1 [   0,   -1,    0,  100 ]   y de  0,0 a +0,5
        i=0 [   0,    0,    0,  100 ]   y de -0,5 a  0,0
       x:  -1,0  -0,5   0,0  +0,5  +1,0
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pf_nav.map_utils import OccupancyMap


def make_info(res, width, height, ox, oy):
    """Imita nav_msgs/MapMetaData."""
    return NS(resolution=res, width=width, height=height,
              origin=NS(position=NS(x=ox, y=oy, z=0.0)))


DATA = [0, 0, 0, 100,
        0, -1, 0, 100,
        0, 0, 0, 100]


@pytest.fixture
def omap():
    return OccupancyMap(make_info(0.5, 4, 3, -1.0, -0.5), DATA)


# ---------------------------------------------------------- construtor ---

def test_metadados(omap):
    assert omap.res == 0.5
    assert (omap.width, omap.height) == (4, 3)
    assert (omap.ox, omap.oy) == (-1.0, -0.5)


def test_grade_formato_e_ordem(omap):
    assert omap.grid.shape == (3, 4)  # (linhas, colunas)
    assert omap.grid[1, 1] == -1      # desconhecido na linha 1, coluna 1
    assert np.all(omap.grid[:, 3] == 100)


def test_aceita_data_como_tupla():
    # rospy entrega msg.data como tupla
    m = OccupancyMap(make_info(0.5, 4, 3, -1.0, -0.5), tuple(DATA))
    assert m.grid.shape == (3, 4)


def test_mascara_livres(omap):
    esperado = np.array([[1, 1, 1, 0],
                         [1, 0, 1, 0],
                         [1, 1, 1, 0]], dtype=bool)
    assert np.array_equal(omap.free, esperado)


def test_campo_de_distancias(omap):
    linha = [1.5, 1.0, 0.5, 0.0]
    assert omap.dist.shape == (3, 4)
    assert np.allclose(omap.dist, [linha, linha, linha])


def test_campo_desconhecido_nao_eh_parede(omap):
    # a célula -1 recebe distância normal (só 100 conta como parede)
    assert np.isclose(omap.dist[1, 1], 1.0)


def test_max_dist(omap):
    assert np.isclose(omap.max_dist, 1.5)


def test_campo_em_metros_com_resolucao_real():
    # parede no centro de um corredor de 21 células a 0,05 m
    data = [0] * 21
    data[10] = 100
    m = OccupancyMap(make_info(0.05, 21, 1, 0.0, 0.0), data)
    assert np.isclose(m.dist[0, 0], 10 * 0.05)
    assert np.isclose(m.dist[0, 13], 3 * 0.05)


def test_campo_distancia_diagonal_euclidiana():
    # parede num canto; distância ao canto oposto é euclidiana, não "em L"
    data = [0] * 16
    data[0] = 100  # linha 0, coluna 0
    m = OccupancyMap(make_info(1.0, 4, 4, 0.0, 0.0), data)
    assert np.isclose(m.dist[3, 3], np.hypot(3, 3))


# ------------------------------------------------------- world_to_grid ---

@pytest.mark.parametrize('x, y, i, j, valid', [
    (0.2, 0.1, 1, 2, True),     # caso calculado na explicação
    (-0.9, -0.4, 0, 0, True),   # canto inferior esquerdo
    (0.9, 0.9, 2, 3, True),     # canto superior direito
    (-1.2, 0.1, 1, -1, False),  # à esquerda
    (0.2, -0.6, -1, 2, False),  # abaixo
    (0.2, 1.2, 3, 2, False),    # acima
    (1.1, 0.1, 1, 4, False),    # à direita
])
def test_world_to_grid_pontos(omap, x, y, i, j, valid):
    ri, rj, rv = omap.world_to_grid(x, y)
    assert (int(ri), int(rj), bool(rv)) == (i, j, valid)


def test_world_to_grid_pouco_fora_eh_invalido(omap):
    # o bug do int(): -0,03 m à esquerda da origem viraria coluna 0
    _, j, valid = omap.world_to_grid(-1.03, 0.1)
    assert j == -1 and not valid


def test_world_to_grid_mapa_nao_quadrado_nao_troca_eixos():
    # 2 linhas x 5 colunas: trocar i e j daria índices fora do lugar
    m = OccupancyMap(make_info(1.0, 5, 2, 0.0, 0.0), [0] * 10)
    i, j, valid = m.world_to_grid(4.5, 1.5)
    assert (int(i), int(j), bool(valid)) == (1, 4, True)


def test_world_to_grid_aceita_lista(omap):
    i, j, valid = omap.world_to_grid([0.2, -1.2], [0.1, 0.1])
    assert list(i) == [1, 1] and list(j) == [2, -1]
    assert list(valid) == [True, False]


def test_world_to_grid_array_2d(omap):
    # formato do filtro: (N partículas, M feixes)
    x = np.full((5, 7), 0.2)
    y = np.full((5, 7), 0.1)
    i, j, valid = omap.world_to_grid(x, y)
    assert i.shape == j.shape == valid.shape == (5, 7)
    assert valid.dtype == bool
    assert np.issubdtype(i.dtype, np.integer)


# --------------------------------------------------------- distance_at ---

def test_distance_at_varios_pontos(omap):
    d = omap.distance_at([0.2, -0.9, 0.7, -1.2], [0.1, -0.4, 0.1, 0.1])
    assert np.allclose(d, [0.5, 1.5, 0.0, 1.5])


@pytest.mark.parametrize('x, y', [(-5.0, 0.0), (5.0, 0.0), (0.0, -5.0), (0.0, 5.0)])
def test_distance_at_fora_do_mapa_eh_max(omap, x, y):
    assert np.isclose(omap.distance_at(x, y), omap.max_dist)


def test_distance_at_indice_negativo_nao_da_a_volta(omap):
    # x = -1,2 dá coluna j = -1. No numpy, -1 é "a última coluna" (a parede,
    # dist 0). Se o distance_at não filtrar pelos válidos, devolveria 0.
    assert np.isclose(omap.distance_at(-1.2, 0.1), omap.max_dist)


def test_distance_at_mantem_formato(omap):
    x = np.zeros((500, 30))
    y = np.zeros((500, 30))
    assert omap.distance_at(x, y).shape == (500, 30)


def test_distance_at_ponto_unico(omap):
    assert np.isclose(omap.distance_at(0.2, 0.1), 0.5)


# --------------------------------------------------------- sample_free ---

def test_sample_free_formato(omap):
    P = omap.sample_free(1000, np.random.default_rng(0))
    assert P.shape == (1000, 3)


def test_sample_free_so_em_celulas_livres(omap):
    P = omap.sample_free(5000, np.random.default_rng(0))
    i, j, valid = omap.world_to_grid(P[:, 0], P[:, 1])
    assert valid.all()
    assert omap.free[i, j].all()


def test_sample_free_cobre_todas_as_livres(omap):
    # com muitas amostras, toda célula livre deve aparecer
    P = omap.sample_free(5000, np.random.default_rng(0))
    i, j, _ = omap.world_to_grid(P[:, 0], P[:, 1])
    visitadas = np.zeros_like(omap.free)
    visitadas[i, j] = True
    assert np.array_equal(visitadas, omap.free)


def test_sample_free_espalha_dentro_da_celula(omap):
    # não pode ficar tudo no canto da célula
    P = omap.sample_free(1000, np.random.default_rng(0))
    frac = ((P[:, 0] - omap.ox) / omap.res) % 1.0
    assert frac.std() > 0.2


def test_sample_free_angulos(omap):
    P = omap.sample_free(5000, np.random.default_rng(0))
    assert np.all(P[:, 2] >= -np.pi) and np.all(P[:, 2] < np.pi)
    assert P[:, 2].std() > 1.0  # espalhado, não constante


def test_sample_free_mesma_seed_mesmo_resultado(omap):
    a = omap.sample_free(100, np.random.default_rng(7))
    b = omap.sample_free(100, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_sample_free_usa_o_rng_recebido(omap):
    # seeds diferentes -> resultados diferentes
    a = omap.sample_free(100, np.random.default_rng(1))
    b = omap.sample_free(100, np.random.default_rng(2))
    assert not np.array_equal(a, b)


def test_sample_free_chamadas_seguidas_diferem(omap):
    # o mesmo gerador, chamado duas vezes, tem que avançar
    rng = np.random.default_rng(0)
    a = omap.sample_free(100, rng)
    b = omap.sample_free(100, rng)
    assert not np.array_equal(a, b)
