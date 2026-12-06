"""Testes dos nós ROS no PC, usando o ROS "de mentira" de fake_ros.py.

Não substituem rodar na VM: só pegam erros de nome, tipo, ordem e lógica
de conversão antes de chegar lá.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

import fake_ros as fr
from sim_helpers import MAX_RANGE, RES, H, W, make_room, raycast

SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'scripts')
ROS_MODULES = ['rospy', 'tf2_ros', 'geometry_msgs', 'geometry_msgs.msg', 'nav_msgs',
               'nav_msgs.msg', 'sensor_msgs', 'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg',
               'gazebo_msgs', 'gazebo_msgs.msg']

LASER_OFFSET = (0.13, 0.0, 0.0)


def load_script(name):
    """Importa scripts/<name>.py como módulo (com o ROS falso já instalado)."""
    spec = importlib.util.spec_from_file_location('node_' + name, os.path.join(SCRIPTS, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def ros():
    """Instala o ROS falso e, no fim do teste, devolve o sys.modules como estava."""
    saved = {m: sys.modules.get(m) for m in ROS_MODULES}
    yield fr
    for m, mod in saved.items():
        if mod is None:
            sys.modules.pop(m, None)
        else:
            sys.modules[m] = mod


def map_msg():
    omap = make_room()
    info = fr.MapMetaData(resolution=RES, width=W, height=H,
                          origin=fr.Pose(position=fr.Point(0.0, 0.0, 0.0),
                                         orientation=fr.Quaternion(0.0, 0.0, 0.0, 1.0)))
    return fr.OccupancyGrid(header=fr.Header(frame_id='map'), info=info,
                            data=tuple(int(v) for v in omap.grid.ravel()))


def scan_msg(ranges=None, frame='laser'):
    n = 360
    ranges = [2.0] * n if ranges is None else list(ranges)
    return fr.LaserScan(header=fr.Header(frame_id=frame), angle_min=-np.pi,
                        angle_max=np.pi - 2 * np.pi / n, angle_increment=2 * np.pi / n,
                        range_min=0.1, range_max=MAX_RANGE, ranges=ranges)


def tf_base_laser(offset=LASER_OFFSET, base='base_link', laser='laser'):
    lx, ly, lth = offset
    q = fr.Quaternion(0.0, 0.0, np.sin(lth / 2), np.cos(lth / 2))
    t = fr.TransformStamped(header=fr.Header(frame_id=base), child_frame_id=laser,
                            transform=fr.Transform(translation=fr.Vector3(lx, ly, 0.2), rotation=q))
    return {(base, laser): t}


def make_pf_node(ros, params=None, **kw):
    p = {'n_particles': 200, 'init_pose': [1.0, 1.0, 0.0], 'init_std': [0.2, 0.2, 0.1]}
    p.update(params or {})
    state = ros.install(params=p,
                        messages={'map': map_msg(), 'scan': kw.get('scan', scan_msg())},
                        tf=kw.get('tf', tf_base_laser()))
    mod = load_script('particle_filter_node')
    return mod.ParticleFilterNode(), state


# ====================================================== particle_filter_node ===

def test_pf_construtor_roda(ros):
    node, state = make_pf_node(ros)
    assert node.pf.P.shape == (200, 3)


def test_pf_construtor_usa_parametros_e_inicializa_nuvem(ros):
    node, _ = make_pf_node(ros, {'n_particles': 300, 'init_pose': [2.0, 1.5, 0.3]})
    assert node.pf.P.shape == (300, 3)
    assert np.allclose(node.pf.P.mean(axis=0), [2.0, 1.5, 0.3], atol=0.05)


def test_pf_construtor_valores_padrao(ros):
    node, _ = make_pf_node(ros)
    assert node.n_beams == 30 and node.update_min_d == 0.05 and node.update_min_a == 0.1
    assert node.base_frame == 'base_link' and node.map_frame == 'map'


def test_pf_construtor_mapa_sensor_e_offset(ros):
    node, _ = make_pf_node(ros)
    assert node.pf.sensor.max_range == MAX_RANGE
    assert node.pf.sensor.omap.width == W and node.pf.sensor.omap.height == H
    assert np.allclose(node.pf.laser_offset, LASER_OFFSET)


def test_pf_construtor_offset_com_rotacao(ros):
    node, _ = make_pf_node(ros, tf=tf_base_laser((0.1, -0.05, 0.3)))
    assert np.allclose(node.pf.laser_offset, (0.1, -0.05, 0.3))


def test_pf_construtor_usa_frame_do_scan(ros):
    # o nome do frame do laser vem do header do scan, não é fixo no código
    node, _ = make_pf_node(ros, scan=scan_msg(frame='hokuyo_link'),
                           tf=tf_base_laser(laser='hokuyo_link'))
    assert np.allclose(node.pf.laser_offset, LASER_OFFSET)


def test_pf_construtor_publishers(ros):
    _, state = make_pf_node(ros)
    pubs = state['publishers']
    assert pubs['pf/pose'].msg_type is ros.PoseStamped
    assert pubs['pf/particles'].msg_type is ros.PoseArray
    assert pubs['pf/spread'].msg_type is ros.Vector3
    assert state['warnings'] == []  # todos com queue_size


def test_pf_construtor_subscribers(ros):
    node, state = make_pf_node(ros)
    subs = state['subscribers']
    assert subs['odom'].msg_type is ros.Odometry
    assert subs['scan'].msg_type is ros.LaserScan
    assert subs['initialpose'].msg_type is ros.PoseWithCovarianceStamped
    assert subs['odom'].callback == node.cb_odom
    assert subs['scan'].callback == node.cb_scan
    assert subs['initialpose'].callback == node.cb_initialpose


def test_pf_construtor_estado_inicial(ros):
    node, _ = make_pf_node(ros)
    assert node.odom is None
    assert node.odom_at_update is None


def quat(th):
    return fr.Quaternion(0.0, 0.0, np.sin(th / 2), np.cos(th / 2))


def odom_msg(x, y, th):
    m = fr.Odometry()
    m.pose.pose.position.x, m.pose.pose.position.y = x, y
    m.pose.pose.orientation = quat(th)
    return m


ROOM = make_room()


def real_scan(pose, stamp=0.0, laser=LASER_OFFSET):
    """Scan de 360 feixes visto da pose real (com o laser deslocado)."""
    omap = ROOM
    tmpl = scan_msg()
    angles = tmpl.angle_min + np.arange(360) * tmpl.angle_increment
    r = raycast(omap, pose, angles, laser=laser)
    r[r >= MAX_RANGE] = np.inf          # sem eco = inf, como o Gazebo
    tmpl.ranges = list(r)
    tmpl.header.stamp = fr.Time(stamp)
    return tmpl


def pose_of(msg):
    p = msg.pose
    return p.position.x, p.position.y, 2 * np.arctan2(p.orientation.z, p.orientation.w)


def test_pf_scan_sem_odometria_e_ignorado(ros):
    node, state = make_pf_node(ros)
    state['subscribers']['scan'].callback(real_scan((1.0, 1.0, 0.0)))
    assert state['publishers']['pf/pose'].sent == []


def test_pf_parado_publica_mas_nao_corrige(ros):
    # o travamento evitado: robô parado tem que continuar recebendo /pf/pose
    node, state = make_pf_node(ros)
    subs, pubs = state['subscribers'], state['publishers']
    w0 = node.pf.w.copy()
    for k in range(5):
        subs['odom'].callback(odom_msg(0.0, 0.0, 0.0))
        subs['scan'].callback(real_scan((1.0, 1.0, 0.0), stamp=k))
    assert len(pubs['pf/pose'].sent) == 4          # o 1º só guarda a referência
    assert np.array_equal(node.pf.w, w0)           # nenhum update
    assert not any('update' in m for _, m in state['log'])


def test_pf_mensagens_publicadas(ros):
    node, state = make_pf_node(ros, {'n_particles': 50})
    subs, pubs = state['subscribers'], state['publishers']
    subs['odom'].callback(odom_msg(0.0, 0.0, 0.0))
    subs['scan'].callback(real_scan((1.0, 1.0, 0.0)))
    subs['scan'].callback(real_scan((1.0, 1.0, 0.0), stamp=7.5))
    pose = pubs['pf/pose'].sent[-1]
    assert pose.header.frame_id == 'map'
    assert pose.header.stamp.to_sec() == 7.5       # carimbo do scan
    assert np.allclose(pose_of(pose), node.pf.estimate())
    parts = pubs['pf/particles'].sent[-1]
    assert parts.header.frame_id == 'map' and len(parts.poses) == 50
    spread = pubs['pf/spread'].sent[-1]
    assert np.allclose((spread.x, spread.y, spread.z), node.pf.spread())


def test_pf_initialpose_reinicia(ros):
    node, state = make_pf_node(ros, {'n_particles': 1000})
    subs = state['subscribers']
    subs['odom'].callback(odom_msg(0.3, 0.2, 0.1))
    m = fr.PoseWithCovarianceStamped()
    m.pose.pose.position.x, m.pose.pose.position.y = 3.0, 2.0
    m.pose.pose.orientation = quat(1.0)
    subs['initialpose'].callback(m)
    assert np.allclose(node.pf.P.mean(axis=0), [3.0, 2.0, 1.0], atol=0.05)
    assert np.allclose(node.pf.w, 1 / 1000)
    assert np.allclose(node.odom_at_update, (0.3, 0.2, 0.1))


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_pf_no_completo_acompanha_o_robo(ros, seed):
    """Robô anda ~2 m numa curva; odometria a 50 Hz com deriva; scan a 10 Hz."""
    node, state = make_pf_node(ros, {'n_particles': 300, 'seed': seed,
                                     'init_pose': [1.0, 0.65, 0.15]})
    subs, pubs = state['subscribers'], state['publishers']
    rng = np.random.default_rng(100 + seed)
    true = np.array([0.8, 0.8, 0.0])
    odo = true.copy()                               # odometria começa certa e deriva
    v, dt = 0.4, 0.02
    erros = []
    for k in range(250):                            # 5 s
        w = 0.6 if k < 125 else -0.2
        step = np.array([v * dt, 0.0, w * dt])
        c, s = np.cos(true[2]), np.sin(true[2])
        true = true + [c * step[0], s * step[0], step[2]]
        noisy = step * (1 + rng.normal(0, 0.05, 3))  # erro de 5% nas rodas
        c, s = np.cos(odo[2]), np.sin(odo[2])
        odo = odo + [c * noisy[0], s * noisy[0], noisy[2]]
        subs['odom'].callback(odom_msg(*odo))
        if k % 5 == 0:                              # scan a 10 Hz
            subs['scan'].callback(real_scan(true, stamp=k * dt))
            if pubs['pf/pose'].sent:                    # o 1º scan só guarda a referência
                x, y, _ = pose_of(pubs['pf/pose'].sent[-1])
                erros.append(np.hypot(x - true[0], y - true[1]))
    deriva = np.hypot(odo[0] - true[0], odo[1] - true[1])
    assert max(erros[-10:]) < 0.10, 'filtro não acompanhou o robô'
    assert any('update' in m for _, m in state['log'])
    assert max(erros[-10:]) < max(deriva, 0.1)      # melhor que a odometria pura


def test_pf_main_cria_o_no(ros, monkeypatch):
    make_pf_node(ros)  # instala o ROS falso com mensagens
    mod = load_script('particle_filter_node')
    nomes = []
    monkeypatch.setattr(sys.modules['rospy'], 'init_node', lambda n, **k: nomes.append(n))
    mod.main()
    assert nomes and 'scan' in fr._state['subscribers']


def test_pf_construtor_loga_mapa_laser_e_pronto(ros):
    _, state = make_pf_node(ros)
    texto = '\n'.join(m for _, m in state['log'])
    assert '80 x 60' in texto
    assert 'laser' in texto and '5.0' in texto
    assert 'pronto' in texto
