"""Geometria do mundo do trabalho: FONTE ÚNICA.

Daqui saem:
  - worlds/mundo.world  (Gazebo)        -> python tools/world_geometry.py
  - a grade do mini-simulador no PC     -> importar WALLS, BOXES, CYLINDERS

Coordenadas em metros, frame do mundo do Gazebo (= frame `map`, pois o
robô nasce em (0, 0, 0)). x para a direita, y para cima, yaw em radianos.

Planta (L de 12 x 12 m), vista de cima:

  y=10 +--------------+
       |corr.|  sala  |
       |sem  |  norte |
       |feição  [B2]  |
       |     |        |
  y=5  |     +---  ...+   <- abertura de 1,5 m em x = 2,5..4
       |   (hall)     |
  y=4  |  C1          +-----------------------+
       |              |              [B3]     |
       |   (0,0)>     .porta 1,2 m    C3      |
       |              |        C2             |
       |     [B1]     |                       |
  y=-2 +--------------+-----------------------+
      x=-2           x=5                     x=10

Cenários difíceis de propósito:
  1. Corredor sem feições (x -2..0, y 5..10): paredes paralelas e lisas,
     a posição AO LONGO dele é ambígua para o LiDAR até ver o fundo.
  2. Porta estreita (1,2 m) entre o salão oeste e a sala leste: o scan muda
     bruscamente ao atravessar, e o go-to-point em linha reta bate na parede
     se o goal estiver do outro lado (precisa de waypoints).
  3. Pilares finos (cilindros de r = 0,15 m): poucas leituras os atingem,
     são marcos fracos no campo de verossimilhança.
  4. Sala leste grande e quase vazia: com alcance curto do laser, poucas
     paredes visíveis.
  5. Caixa girada 30° na sala norte: quebra a simetria de ângulos retos.
"""
import math

WALL_THICKNESS = 0.15
WALL_HEIGHT = 1.0

# (nome, x_centro, y_centro, comprimento, yaw)
# Paredes externas com +0,15 m para fechar os cantos.
WALLS = [
    ('ext_sul',        4.0, -2.0, 12.15, 0.0),
    ('ext_leste',     10.0,  1.0,  6.15, math.pi / 2),
    ('ext_norte_l',    7.0,  4.0,  6.15, 0.0),
    ('ext_leste_n',    4.0,  7.0,  6.15, math.pi / 2),
    ('ext_norte',      1.0, 10.0,  6.15, 0.0),
    ('ext_oeste',     -2.0,  4.0, 12.15, math.pi / 2),
    # divisória com porta em y = 1,0 .. 2,2
    ('div_porta_inf',  5.0, -0.5,  3.0,  math.pi / 2),
    ('div_porta_sup',  5.0,  3.1,  1.8,  math.pi / 2),
    # corredor sem feições e sala norte
    ('corredor',       0.0,  7.5,  5.0,  math.pi / 2),
    ('sala_norte_sul', 1.25, 5.0,  2.5,  0.0),
]

# (nome, x, y, tamanho_x, tamanho_y, yaw)
BOXES = [
    ('caixa_b1', 2.0, -1.0, 0.8, 0.8, 0.0),
    ('caixa_b2', 2.0,  8.0, 1.2, 0.6, math.radians(30)),
    ('caixa_b3', 8.8,  3.2, 1.6, 0.6, 0.0),
]

# (nome, x, y, raio)
CYLINDERS = [
    ('pilar_c1', -1.2, 2.5, 0.15),
    ('pilar_c2',  7.0, 0.0, 0.15),
    ('pilar_c3',  8.5, 1.8, 0.15),
]

SPAWN = (0.0, 0.0, 0.0)

# Goals sugeridos para os experimentos. 'waypoints' = pontos intermediários
# necessários porque o go-to-point anda em linha reta e não desvia.
GOALS = {
    'G1_facil':      {'goal': (3.0, 1.5),  'waypoints': []},
    'G2_porta':      {'goal': (8.5, 0.5),  'waypoints': [(4.3, 1.6), (5.7, 1.6)]},
    'G3_corredor':   {'goal': (-1.0, 9.0), 'waypoints': []},
    'G4_sala_norte': {'goal': (3.3, 8.8),  'waypoints': [(3.3, 4.5), (3.3, 5.6)]},
}


# ---------------------------------------------------------------- SDF ---

def _box_link(name, x, y, sx, sy, sz, yaw):
    geom = '<box><size>{:.3f} {:.3f} {:.3f}</size></box>'.format(sx, sy, sz)
    return _link(name, x, y, sz / 2, yaw, geom)


def _cyl_link(name, x, y, r, h):
    geom = '<cylinder><radius>{:.3f}</radius><length>{:.3f}</length></cylinder>'.format(r, h)
    return _link(name, x, y, h / 2, 0.0, geom)


def _link(name, x, y, z, yaw, geom):
    return """      <link name="{n}">
        <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
        <collision name="{n}_col"><geometry>{g}</geometry></collision>
        <visual name="{n}_vis"><geometry>{g}</geometry>
          <material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Grey</name></script></material>
        </visual>
      </link>""".format(n=name, x=x, y=y, z=z, yaw=yaw, g=geom)


def build_sdf():
    links = []
    for n, x, y, length, yaw in WALLS:
        links.append(_box_link(n, x, y, length, WALL_THICKNESS, WALL_HEIGHT, yaw))
    for n, x, y, sx, sy, yaw in BOXES:
        links.append(_box_link(n, x, y, sx, sy, WALL_HEIGHT, yaw))
    for n, x, y, r in CYLINDERS:
        links.append(_cyl_link(n, x, y, r, WALL_HEIGHT))
    return """<?xml version="1.0"?>
<!-- GERADO por tools/world_geometry.py. Não edite à mão: edite o .py e rode de novo. -->
<sdf version="1.6">
  <world name="mundo">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <model name="ambiente">
      <static>true</static>
{links}
    </model>
  </world>
</sdf>
""".format(links='\n'.join(links))


if __name__ == '__main__':
    import os
    out = os.path.join(os.path.dirname(__file__), '..', 'worlds', 'mundo.world')
    with open(out, 'w', newline='\n') as f:
        f.write(build_sdf())
    print('escrito:', os.path.abspath(out))
