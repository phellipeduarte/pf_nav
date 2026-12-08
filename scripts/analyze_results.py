#!/usr/bin/env python3
"""Script offline: CSVs de results/ -> gráficos do relatório (Fase 5).

Lê os CSVs gravados pelo evaluator_node (colunas t, fonte, x, y, th,
x_real, y_real, th_real) e gera, numa pasta de saída:

  resumo.csv                 uma linha por (arquivo, fonte): RMSE, erro médio/máx/final...
  resumo_por_config.csv      média ± desvio entre repetições da mesma configuração
  erro_<arquivo>.png         erro de posição x tempo (filtro e AMCL)
  trajetoria_<arquivo>.png   trajetória real x estimada, sobre o mapa (se --map)
  rmse_por_config.png        RMSE médio ± desvio por configuração (se houver repetições)

Convenção de nomes para agrupar repetições: o sufixo _s<número> é a seed.
  exp4_N100_s0.csv, exp4_N100_s1.csv, exp4_N100_s2.csv  -> configuração "exp4_N100"

Uso (não precisa de ROS):
  python3 analyze_results.py results/*.csv --map maps/mundo.yaml --out results/figuras
  python3 analyze_results.py results/exp2_*.csv --goal 2.0 1.0      (erro final no goal)
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                  # só gera arquivos, sem janela (funciona sem tela)
import matplotlib.pyplot as plt        # noqa: E402

# Cores: a cor segue a entidade, em todos os gráficos (paleta validada, slots 1 e 2).
COLORS = {'pf': '#257de0', 'amcl': '#f47230'}
LABELS = {'pf': 'Filtro de partículas', 'amcl': 'AMCL'}
REAL_COLOR = '#191919'                 # pose real: tinta neutra, não é série comparada
INK = '#191919'
INK_2 = '#666666'
GRID = '#e5e5e5'
SOURCES = ('pf', 'amcl')


# ---------------------------------------------------------------- métricas ---

def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


def add_errors(df):
    """Acrescenta as colunas de erro (as métricas da Fase 5 do roadmap)."""
    df = df.copy()
    df['erro'] = np.hypot(df['x'] - df['x_real'], df['y'] - df['y_real'])
    df['erro_th'] = np.abs(wrap_angle(df['th'] - df['th_real']))
    return df


def rmse(e):
    e = np.asarray(e, dtype=float)
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float('nan')


def config_of(path):
    """'results/exp4_N100_s2.csv' -> 'exp4_N100' (tira o sufixo _s<seed>)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r'_s\d+$', '', stem)


def load_run(path):
    df = pd.read_csv(path)
    df['t'] = df['t'] - df['t'].min()  # tempo relativo ao início da rodada
    est = add_errors(df[df['fonte'].isin(SOURCES)].dropna(subset=['x', 'y', 'th']))
    chegou = df[df['fonte'] == 'chegou']
    return est, chegou


def summarize_run(path, est, chegou, goal=None):
    """Uma linha por fonte presente no arquivo."""
    rows = []
    for fonte in SOURCES:
        d = est[est['fonte'] == fonte]
        if d.empty:
            continue
        row = {
            'arquivo': os.path.basename(path),
            'config': config_of(path),
            'fonte': fonte,
            'n': len(d),
            'rmse_m': rmse(d['erro']),
            'erro_medio_m': float(d['erro'].mean()),
            'erro_max_m': float(d['erro'].max()),
            'erro_final_m': float(d['erro'].iloc[-1]),
            'rmse_th_rad': rmse(d['erro_th']),
            'duracao_s': float(d['t'].max()),
        }
        if not chegou.empty:
            c = chegou.iloc[0]
            row['tempo_ate_chegar_s'] = float(c['t'])
            if goal is not None:
                row['erro_no_goal_m'] = float(np.hypot(c['x_real'] - goal[0], c['y_real'] - goal[1]))
        rows.append(row)
    return rows


def summarize_configs(resumo):
    """Média e desvio-padrão entre as repetições (seeds) de cada configuração."""
    metricas = [c for c in ('rmse_m', 'erro_medio_m', 'erro_final_m', 'rmse_th_rad',
                            'tempo_ate_chegar_s', 'erro_no_goal_m') if c in resumo]
    g = resumo.groupby(['config', 'fonte'])[metricas]
    out = g.mean().add_suffix('_media').join(g.std(ddof=1).add_suffix('_desvio'))
    out.insert(0, 'repeticoes', g.size())
    return out.reset_index()


# -------------------------------------------------------------------- mapa ---

def read_pgm(path):
    """Lê uma imagem PGM (P5 binário ou P2 texto), o formato do map_saver."""
    with open(path, 'rb') as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:                      # magic, largura, altura, maxval
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':           # comentário até o fim da linha
            pos = data.index(b'\n', pos) + 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic == b'P5':
        dtype = np.uint8 if maxval < 256 else '>u2'
        img = np.frombuffer(data[pos + 1:], dtype=dtype, count=w * h)
    elif magic == b'P2':
        img = np.array(data[pos:].split()[:w * h], dtype=int)
    else:
        raise ValueError('formato PGM não suportado: %r' % magic)
    return img.reshape(h, w)


def read_map(yaml_path):
    """Lê o .yaml do map_server (sem depender do PyYAML) e a imagem dele."""
    with open(yaml_path) as f:
        text = f.read()
    image = re.search(r'^image:\s*(.+?)\s*$', text, re.M).group(1).strip('\'"')
    res = float(re.search(r'^resolution:\s*([-\d.eE+]+)', text, re.M).group(1))
    origin = [float(v) for v in re.search(r'^origin:\s*\[([^\]]*)\]', text, re.M).group(1).split(',')]
    if not os.path.isabs(image):
        image = os.path.join(os.path.dirname(yaml_path), image)
    if not os.path.isfile(image):
        # caminho absoluto de outra máquina (ex.: /home/... vindo da VM): usa o .pgm ao lado do .yaml
        image = os.path.join(os.path.dirname(yaml_path), os.path.basename(image))
    img = read_pgm(image)
    h, w = img.shape
    extent = [origin[0], origin[0] + w * res, origin[1], origin[1] + h * res]
    return img, extent


# ---------------------------------------------------------------- gráficos ---

def style_axes(ax):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, text, sub=None):
    ax.set_title(text, loc='left', fontsize=12, color=INK, pad=24 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK_2, va='bottom')


def plot_error(est, name, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4))
    style_axes(ax)
    finais = []
    for fonte in SOURCES:
        d = est[est['fonte'] == fonte]
        if d.empty:
            continue
        ax.plot(d['t'], d['erro'], color=COLORS[fonte], linewidth=2, label=LABELS[fonte])
        finais.append((d['erro'].iloc[-1], d['t'].iloc[-1],
                       '%s\nRMSE %.3f m' % (LABELS[fonte], rmse(d['erro']))))
    ax.set_xlabel('tempo (s)', color=INK_2, fontsize=10)
    ax.set_ylabel('erro de posição (m)', color=INK_2, fontsize=10)
    ax.set_ylim(bottom=0)
    # rótulos diretos no fim de cada linha (identidade não depende só da cor),
    # afastados verticalmente para não se sobreporem
    y0, y1 = ax.get_ylim()
    gap = 0.12 * (y1 - y0)
    ys = []
    for y, t, txt in sorted(finais):
        y = max(y, ys[-1] + gap) if ys else y
        ys.append(y)
        ax.annotate(txt, xy=(t, y), xytext=(8, 0), textcoords='offset points',
                    va='center', fontsize=8.5, color=INK, annotation_clip=False)
    fig.subplots_adjust(right=0.80)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    title(ax, 'Erro de posição ao longo do tempo', name)
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    path = os.path.join(out_dir, 'erro_%s.png' % name)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return path


def plot_trajectory(est, name, out_dir, map_data=None):
    fig, ax = plt.subplots(figsize=(7, 7))
    style_axes(ax)
    if map_data is not None:
        img, extent = map_data
        ax.imshow(img, cmap='gray', extent=extent, origin='upper', vmin=0, vmax=255, alpha=0.55)
    real = est.sort_values('t')
    ax.plot(real['x_real'], real['y_real'], color=REAL_COLOR, linewidth=2, label='Pose real')
    for fonte in SOURCES:
        d = est[est['fonte'] == fonte]
        if d.empty:
            continue
        ax.plot(d['x'], d['y'], color=COLORS[fonte], linewidth=2, label=LABELS[fonte])
    ax.plot(real['x_real'].iloc[0], real['y_real'].iloc[0], 'o', color=REAL_COLOR,
            markersize=8, markeredgecolor='white', markeredgewidth=2)
    ax.annotate('início', (real['x_real'].iloc[0], real['y_real'].iloc[0]), xytext=(8, -12),
                textcoords='offset points', fontsize=9, color=INK)
    ax.set_aspect('equal')
    if map_data is None:
        ax.margins(0.1)
    ax.set_xlabel('x (m)', color=INK_2, fontsize=10)
    ax.set_ylabel('y (m)', color=INK_2, fontsize=10)
    ax.legend(frameon=True, facecolor='white', edgecolor=GRID, fontsize=9, loc='best')
    title(ax, 'Trajetória real e estimada', name)
    fig.tight_layout()
    path = os.path.join(out_dir, 'trajetoria_%s.png' % name)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return path


def plot_rmse_configs(por_config, out_dir):
    configs = list(dict.fromkeys(por_config['config']))
    fontes = [f for f in SOURCES if f in set(por_config['fonte'])]
    width = min(0.8 / len(fontes), 0.22)     # barras finas, mesmo com poucas configurações
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(configs) + 2), 4))
    style_axes(ax)
    ax.grid(True, axis='y', color=GRID, linewidth=0.8)
    ax.grid(False, axis='x')
    for k, fonte in enumerate(fontes):
        d = por_config[por_config['fonte'] == fonte].set_index('config').reindex(configs)
        xs = np.arange(len(configs)) + (k - (len(fontes) - 1) / 2) * width
        err = d['rmse_m_desvio'].fillna(0).values
        ax.bar(xs, d['rmse_m_media'].values, width=width * 0.9, color=COLORS[fonte],
               edgecolor='white', linewidth=2, label=LABELS[fonte],
               yerr=err, error_kw={'ecolor': INK_2, 'elinewidth': 1, 'capsize': 3})
        for x, m, s, n in zip(xs, d['rmse_m_media'].values, err, d['repeticoes'].values):
            if np.isfinite(m):
                ax.annotate('%.3f' % m, (x, m + s), xytext=(0, 7), textcoords='offset points',
                            ha='center', fontsize=8, color=INK)
    ax.set_xlim(-0.6, len(configs) - 0.4)
    ax.margins(y=0.12)
    ax.set_xticks(np.arange(len(configs)))
    ax.set_xticklabels(configs, fontsize=9, color=INK_2)
    ax.set_ylabel('RMSE de posição (m)', color=INK_2, fontsize=10)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    title(ax, 'RMSE por configuração', 'média ± desvio-padrão entre repetições (seeds)')
    fig.tight_layout()
    path = os.path.join(out_dir, 'rmse_por_config.png')
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    return path


# -------------------------------------------------------------------- main ---

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('csvs', nargs='+', help='CSVs do evaluator (aceita curingas: results/*.csv)')
    ap.add_argument('--out', default=None, help='pasta de saída (padrão: <pasta do 1º CSV>/figuras)')
    ap.add_argument('--map', default=None, help='maps/mundo.yaml, para desenhar o mapa no fundo')
    ap.add_argument('--goal', nargs=2, type=float, default=None, metavar=('X', 'Y'),
                    help='goal do experimento 2, para o erro final no goal')
    ap.add_argument('--sem-figuras', action='store_true', help='só as tabelas')
    args = ap.parse_args(argv)

    paths = sorted({p for pat in args.csvs for p in (glob.glob(pat) or [pat])})
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        ap.error('arquivo(s) não encontrado(s): %s' % ', '.join(missing))

    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(paths[0])), 'figuras')
    os.makedirs(out_dir, exist_ok=True)
    map_data = read_map(args.map) if args.map else None

    linhas, figuras = [], []
    for path in paths:
        est, chegou = load_run(path)
        if est.empty:
            print('aviso: %s não tem estimativas (pf/amcl), pulando' % path, file=sys.stderr)
            continue
        linhas += summarize_run(path, est, chegou, args.goal)
        if not args.sem_figuras:
            name = os.path.splitext(os.path.basename(path))[0]
            figuras.append(plot_error(est, name, out_dir))
            figuras.append(plot_trajectory(est, name, out_dir, map_data))

    if not linhas:
        print('nenhuma estimativa encontrada nos CSVs', file=sys.stderr)
        return 1

    resumo = pd.DataFrame(linhas)
    resumo.to_csv(os.path.join(out_dir, 'resumo.csv'), index=False)
    por_config = summarize_configs(resumo)
    por_config.to_csv(os.path.join(out_dir, 'resumo_por_config.csv'), index=False)
    if not args.sem_figuras and (por_config['repeticoes'] > 1).any():
        figuras.append(plot_rmse_configs(por_config, out_dir))

    with pd.option_context('display.float_format', '{:.4f}'.format, 'display.width', 140):
        print('\n=== por rodada ===')
        print(resumo.drop(columns=['config']).to_string(index=False))
        print('\n=== por configuração (média ± desvio entre seeds) ===')
        print(por_config.to_string(index=False))
    print('\nsaída em %s (%d figuras)' % (out_dir, len(figuras)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
