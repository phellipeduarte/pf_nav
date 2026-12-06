"""Testes de pf_nav.resampling."""
import numpy as np
import pytest

from pf_nav.resampling import effective_sample_size, systematic_resample


class FixedRng:
    """Imita np.random.Generator devolvendo sempre o mesmo random()."""

    def __init__(self, u):
        self.u = u

    def random(self, *args, **kwargs):
        return self.u


# ----------------------------------------------- effective_sample_size ---

@pytest.mark.parametrize('w, esperado', [
    ([0.25, 0.25, 0.25, 0.25], 4.0),
    ([0.0, 1.0, 0.0, 0.0], 1.0),
    ([0.1, 0.5, 0.1, 0.3], 1 / 0.36),
    ([0.5, 0.5], 2.0),
])
def test_ess_valores(w, esperado):
    assert np.isclose(effective_sample_size(w), esperado)


def test_ess_entre_1_e_N():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.random(100)
        w /= w.sum()
        n = effective_sample_size(w)
        assert 1.0 <= n <= 100.0 + 1e-9


def test_ess_aceita_array():
    assert np.isclose(effective_sample_size(np.full(500, 1 / 500)), 500)


# ------------------------------------------------- systematic_resample ---

def test_peso_unico_leva_tudo():
    # o teste do roadmap: (0, 1, 0) -> todos os índices iguais a 1
    for seed in range(20):
        idx = systematic_resample([0.0, 1.0, 0.0], np.random.default_rng(seed))
        assert list(idx) == [1, 1, 1]


def test_pesos_iguais_uma_copia_de_cada():
    for seed in range(20):
        idx = systematic_resample([0.25] * 4, np.random.default_rng(seed))
        assert sorted(idx) == [0, 1, 2, 3]


def test_exemplo_da_explicacao():
    # u = 0,2 -> ponteiros 0,05 / 0,30 / 0,55 / 0,80
    idx = systematic_resample([0.1, 0.5, 0.1, 0.3], FixedRng(0.2))
    assert list(idx) == [0, 1, 1, 3]


def test_particula_de_50_porcento_sempre_tem_2_copias():
    for seed in range(50):
        idx = systematic_resample([0.1, 0.5, 0.1, 0.3], np.random.default_rng(seed))
        assert np.sum(idx == 1) == 2


def test_formato_e_tipo():
    w = np.full(500, 1 / 500)
    idx = systematic_resample(w, np.random.default_rng(0))
    assert idx.shape == (500,)
    assert np.issubdtype(idx.dtype, np.integer)


def test_indices_sempre_validos():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.random(200)
        w /= w.sum()
        idx = systematic_resample(w, rng)
        assert idx.min() >= 0 and idx.max() < 200


def test_copias_entre_floor_e_ceil():
    # propriedade da sistemática: cada partícula recebe floor(wN) ou ceil(wN)
    rng = np.random.default_rng(1)
    N = 1000
    w = rng.random(N) ** 4   # pesos bem desiguais
    w /= w.sum()
    idx = systematic_resample(w, rng)
    copias = np.bincount(idx, minlength=N)
    esperado = w * N
    assert np.all(copias >= np.floor(esperado) - 1e-9)
    assert np.all(copias <= np.ceil(esperado) + 1e-9)


def test_peso_zero_nunca_eh_escolhido():
    w = np.array([0.0, 0.3, 0.0, 0.0, 0.7, 0.0])
    for seed in range(50):
        idx = systematic_resample(w, np.random.default_rng(seed))
        assert set(idx) <= {1, 4}


def test_peso_zero_com_ponteiro_exatamente_em_zero():
    # rng.random() pode devolver 0.0; com side='left' escolheria o índice 0
    idx = systematic_resample([0.0, 1.0, 0.0], FixedRng(0.0))
    assert list(idx) == [1, 1, 1]


def test_soma_um_pouco_menor_que_1_nao_gera_indice_invalido():
    # arredondamento: os pesos somam 0,999999999 e o último ponteiro cai
    # depois do fim da régua -> índice N (inexistente) sem o c[-1] = 1.0
    w = np.full(3, 0.333333333)
    idx = systematic_resample(w, FixedRng(0.9999999999))
    assert idx.max() < 3


def test_mesma_seed_mesmo_resultado():
    w = np.random.default_rng(0).random(100)
    w /= w.sum()
    a = systematic_resample(w, np.random.default_rng(5))
    b = systematic_resample(w, np.random.default_rng(5))
    assert np.array_equal(a, b)


def test_nao_altera_w():
    w = np.array([0.1, 0.5, 0.1, 0.3])
    copia = w.copy()
    systematic_resample(w, np.random.default_rng(0))
    assert np.array_equal(w, copia)
