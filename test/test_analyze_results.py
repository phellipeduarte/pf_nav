"""Testes de scripts/analyze_results.py (com CSVs de mentira de erro conhecido)."""
import csv
import importlib.util
import os

import numpy as np
import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'analyze_results.py')
spec = importlib.util.spec_from_file_location('analyze_results', SCRIPT)
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)

HEADER = ['t', 'fonte', 'x', 'y', 'th', 'x_real', 'y_real', 'th_real']


def write_run(path, n=50, off_pf=(0.1, 0.0, 0.0), off_amcl=(0.0, 0.2, 0.0),
              chegou=True, t0=100.0, th0=0.0):
    """Robô anda em linha reta; pf erra off_pf, amcl erra off_amcl (constantes)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for k in range(n):
            t = t0 + 0.2 * k
            real = (0.05 * k, 0.0, th0)
            for fonte, off in (('pf', off_pf), ('amcl', off_amcl)):
                if off is None:
                    continue
                est = (real[0] + off[0], real[1] + off[1], real[2] + off[2])
                w.writerow([t, fonte, *est, *real])
        if chegou:
            w.writerow([t0 + 0.2 * n, 'chegou', '', '', '', 0.05 * (n - 1), 0.0, th0])


# ------------------------------------------------------------- métricas ---

def test_rmse():
    assert ar.rmse([3.0, 4.0]) == pytest.approx(np.sqrt(12.5))
    assert np.isnan(ar.rmse([]))


def test_config_of_tira_a_seed():
    assert ar.config_of('results/exp4_N100_s2.csv') == 'exp4_N100'
    assert ar.config_of('exp1.csv') == 'exp1'
    assert ar.config_of('/a/b/exp3_ruido_s10.csv') == 'exp3_ruido'


def test_resumo_valores_conhecidos(tmp_path):
    p = str(tmp_path / 'exp1_s0.csv')
    write_run(p)
    est, chegou = ar.load_run(p)
    linhas = {r['fonte']: r for r in ar.summarize_run(p, est, chegou)}
    assert linhas['pf']['rmse_m'] == pytest.approx(0.1)
    assert linhas['amcl']['rmse_m'] == pytest.approx(0.2)
    assert linhas['pf']['erro_final_m'] == pytest.approx(0.1)
    assert linhas['pf']['n'] == 50
    assert linhas['pf']['duracao_s'] == pytest.approx(0.2 * 49)     # tempo relativo
    assert linhas['pf']['tempo_ate_chegar_s'] == pytest.approx(10.0)
    assert linhas['pf']['config'] == 'exp1'


def test_erro_de_angulo_na_emenda_pi(tmp_path):
    p = str(tmp_path / 'a.csv')
    write_run(p, off_pf=(0, 0, -6.2), off_amcl=None, th0=3.1)  # 3,1 -> -3,1
    est, chegou = ar.load_run(p)
    linha = ar.summarize_run(p, est, chegou)[0]
    assert linha['rmse_th_rad'] == pytest.approx(2 * np.pi - 6.2)


def test_erro_no_goal(tmp_path):
    p = str(tmp_path / 'exp2.csv')
    write_run(p, n=21)                    # para em x = 1,0
    est, chegou = ar.load_run(p)
    linha = ar.summarize_run(p, est, chegou, goal=(1.0, 0.3))[0]
    assert linha['erro_no_goal_m'] == pytest.approx(0.3)


def test_so_pf_sem_amcl(tmp_path):
    p = str(tmp_path / 'b.csv')
    write_run(p, off_amcl=None, chegou=False)
    est, chegou = ar.load_run(p)
    linhas = ar.summarize_run(p, est, chegou)
    assert [r['fonte'] for r in linhas] == ['pf']
    assert 'tempo_ate_chegar_s' not in linhas[0]


def test_media_e_desvio_entre_seeds(tmp_path):
    linhas = []
    for s, e in enumerate([0.1, 0.2, 0.3]):
        p = str(tmp_path / ('exp4_N100_s%d.csv' % s))
        write_run(p, off_pf=(e, 0, 0), off_amcl=None)
        est, chegou = ar.load_run(p)
        linhas += ar.summarize_run(p, est, chegou)
    import pandas as pd
    pc = ar.summarize_configs(pd.DataFrame(linhas))
    row = pc.iloc[0]
    assert row['config'] == 'exp4_N100' and row['repeticoes'] == 3
    assert row['rmse_m_media'] == pytest.approx(0.2)
    assert row['rmse_m_desvio'] == pytest.approx(0.1)        # desvio amostral


# ------------------------------------------------------------------ mapa ---

def write_pgm(path, img, binary=True):
    h, w = img.shape
    with open(path, 'wb') as f:
        if binary:
            f.write(b'P5\n# CREATOR: map_saver.cpp 0.050 m/pix\n%d %d\n255\n' % (w, h))
            f.write(img.astype(np.uint8).tobytes())
        else:
            f.write(b'P2\n%d %d\n255\n' % (w, h))
            f.write(' '.join(str(v) for v in img.ravel()).encode())


@pytest.mark.parametrize('binary', [True, False])
def test_read_pgm(tmp_path, binary):
    img = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20
    p = str(tmp_path / 'm.pgm')
    write_pgm(p, img, binary)
    assert np.array_equal(ar.read_pgm(p), img)


def test_read_map_extent(tmp_path):
    write_pgm(str(tmp_path / 'mundo.pgm'), np.full((60, 80), 254, dtype=np.uint8))
    (tmp_path / 'mundo.yaml').write_text(
        'image: mundo.pgm\nresolution: 0.050000\norigin: [-3.000000, -3.000000, 0.000000]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    img, extent = ar.read_map(str(tmp_path / 'mundo.yaml'))
    assert img.shape == (60, 80)
    assert extent == pytest.approx([-3.0, 1.0, -3.0, 0.0])


def test_read_map_caminho_absoluto_de_outra_maquina(tmp_path):
    write_pgm(str(tmp_path / 'mundo.pgm'), np.full((10, 20), 254, dtype=np.uint8))
    (tmp_path / 'mundo.yaml').write_text(
        'image: /home/outra_pessoa/pf_ws/src/pf_nav/maps/mundo.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n')
    img, _ = ar.read_map(str(tmp_path / 'mundo.yaml'))
    assert img.shape == (10, 20)


def test_mapa_do_repositorio(tmp_path):
    # o mapa real feito na VM: caminho relativo, 0,05 m, origem (-3, -3)
    yaml = os.path.join(os.path.dirname(__file__), '..', 'maps', 'mundo.yaml')
    if not os.path.isfile(yaml):
        pytest.skip('mapa ainda não gerado')
    with open(yaml) as f:
        texto = f.read()
    assert re_search(r'^image:\s*mundo\.pgm\s*$', texto)
    img, extent = ar.read_map(yaml)
    assert extent[0] == pytest.approx(-3.0) and extent[2] == pytest.approx(-3.0)
    assert img.shape[0] * 0.05 == pytest.approx(extent[3] - extent[2])


def re_search(pattern, text):
    import re
    return re.search(pattern, text, re.M)


# ---------------------------------------------------------- ponta a ponta ---

def test_main_gera_tudo(tmp_path, capsys):
    for s in range(2):
        write_run(str(tmp_path / 'res' / ('exp1_s%d.csv' % s)), off_pf=(0.1 + 0.02 * s, 0, 0))
    write_pgm(str(tmp_path / 'mundo.pgm'), np.full((60, 80), 254, dtype=np.uint8))
    (tmp_path / 'mundo.yaml').write_text('image: mundo.pgm\nresolution: 0.05\norigin: [-1.0, -1.0, 0.0]\n')
    out = tmp_path / 'figs'
    rc = ar.main([str(tmp_path / 'res' / '*.csv'), '--map', str(tmp_path / 'mundo.yaml'),
                  '--out', str(out), '--goal', '2.45', '0.0'])
    assert rc == 0
    nomes = set(os.listdir(str(out)))
    assert {'resumo.csv', 'resumo_por_config.csv', 'rmse_por_config.png',
            'erro_exp1_s0.png', 'trajetoria_exp1_s1.png'} <= nomes
    texto = capsys.readouterr().out
    assert 'exp1' in texto and 'por configuração' in texto


def test_main_arquivo_inexistente(tmp_path):
    with pytest.raises(SystemExit):
        ar.main([str(tmp_path / 'nao_existe.csv')])


def test_main_sem_figuras(tmp_path):
    write_run(str(tmp_path / 'r.csv'))
    out = tmp_path / 'o'
    assert ar.main([str(tmp_path / 'r.csv'), '--out', str(out), '--sem-figuras']) == 0
    assert sorted(os.listdir(str(out))) == ['resumo.csv', 'resumo_por_config.csv']
