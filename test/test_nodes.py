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


def test_pf_publica_tf_map_odom_que_leva_a_odometria_a_estimativa(ros):
    node, state = make_pf_node(ros, {'n_particles': 200})
    subs = state['subscribers']
    # odometria derivou: acha que está 0,3 m à frente e girado 0,1 rad
    subs['odom'].callback(odom_msg(1.3, 1.0, 0.1))
    subs['scan'].callback(real_scan((1.0, 1.0, 0.0), stamp=5.0))
    subs['odom'].callback(odom_msg(1.4, 1.0, 0.1))
    subs['scan'].callback(real_scan((1.1, 1.0, 0.0), stamp=5.2))
    t = state['tf_sent'][-1]
    assert (t.header.frame_id, t.child_frame_id) == ('map', 'odom')
    assert t.header.stamp.to_sec() == pytest.approx(5.3)          # scan + tolerância
    tx, ty, tth = (t.transform.translation.x, t.transform.translation.y,
                   2 * np.arctan2(t.transform.rotation.z, t.transform.rotation.w))
    ox, oy, oth = node.odom_at_update
    # T ∘ odom = estimativa
    ex = tx + np.cos(tth) * ox - np.sin(tth) * oy
    ey = ty + np.sin(tth) * ox + np.cos(tth) * oy
    assert np.allclose((ex, ey), node.pf.estimate()[:2])


def test_pf_sem_tf_quando_desligado(ros):
    # no amcl.launch quem publica map->odom é o AMCL
    node, state = make_pf_node(ros, {'publish_tf': False})
    subs = state['subscribers']
    subs['odom'].callback(odom_msg(0.0, 0.0, 0.0))
    subs['scan'].callback(real_scan((1.0, 1.0, 0.0)))
    subs['scan'].callback(real_scan((1.0, 1.0, 0.0)))
    assert state['tf_sent'] == [] and state['publishers']['pf/pose'].sent


def test_pf_main_cria_o_no(ros, monkeypatch):
    make_pf_node(ros)  # instala o ROS falso com mensagens
    mod = load_script('particle_filter_node')
    nomes = []
    monkeypatch.setattr(sys.modules['rospy'], 'init_node', lambda n, **k: nomes.append(n))
    mod.main()
    assert nomes and 'scan' in fr._state['subscribers']


# ========================================================= go_to_point_node ===

def make_ctrl_node(ros, params=None):
    state = ros.install(params=params or {})
    node = load_script('go_to_point_node').GoToPointNode()
    return node, state


def pose_stamped(x, y, th):
    m = fr.PoseStamped(header=fr.Header(frame_id='map'))
    m.pose.position.x, m.pose.position.y = x, y
    m.pose.orientation = quat(th)
    return m


def cmds(state):
    return [(c.linear.x, c.angular.z) for c in state['publishers']['cmd_vel'].sent]


def drive(node, state, start, steps=1500, spread=(0.05, 0.05), pose_topic='pf/pose'):
    """Robô de mentira: obedece o /cmd_vel e devolve a pose a 10 Hz."""
    subs = state['subscribers']
    x, y, th = start
    path = [(x, y)]
    for _ in range(steps):
        subs[pose_topic].callback(pose_stamped(x, y, th))
        if spread is not None:
            subs['pf/spread'].callback(fr.Vector3(spread[0], spread[1], 0.02))
        node.step()
        state['now'] += 0.1                        # o relógio anda 0,1 s por ciclo
        sent = state['publishers']['cmd_vel'].sent
        v, w = (sent[-1].linear.x, sent[-1].angular.z) if sent else (0.0, 0.0)
        x += v * np.cos(th) * 0.1
        y += v * np.sin(th) * 0.1
        th = np.arctan2(np.sin(th + w * 0.1), np.cos(th + w * 0.1))
        path.append((x, y))
        if node.state == 'CHEGOU':
            break
    return np.array(path)


def test_ctrl_construtor(ros):
    node, state = make_ctrl_node(ros, {'route': [[1, 2], [3, 4]]})
    assert node.state == 'AGUARDANDO' and node.goals == [[1, 2], [3, 4]]
    assert state['publishers']['cmd_vel'].msg_type is ros.Twist
    assert state['publishers']['goal_reached'].msg_type is ros.Bool
    assert set(state['subscribers']) == {'pf/pose', 'goal', 'pf/spread'}
    assert state['warnings'] == []
    assert len(state['shutdown_hooks']) == 1


def test_ctrl_rota_nao_altera_parametro(ros):
    node, _ = make_ctrl_node(ros, {'route': [[1, 2]]})
    node.goals.pop(0)
    assert node.route == [[1, 2]]


def test_ctrl_pose_topic_configuravel(ros):
    _, state = make_ctrl_node(ros, {'pose_topic': 'ground_truth/pose'})
    assert 'ground_truth/pose' in state['subscribers']


def test_ctrl_callbacks_guardam(ros):
    node, state = make_ctrl_node(ros)
    subs = state['subscribers']
    state['now'] = 3.0
    subs['pf/pose'].callback(pose_stamped(1.0, 2.0, 0.5))
    assert np.allclose(node.pose, (1.0, 2.0, 0.5)) and node.pose_time.to_sec() == 3.0
    subs['pf/spread'].callback(fr.Vector3(0.1, 0.2, 0.3))
    assert node.spread == (0.1, 0.2)
    subs['goal'].callback(pose_stamped(4.0, 5.0, 0.0))
    assert node.goals == [[4.0, 5.0]] and node.state == 'AGUARDANDO'


def test_ctrl_sem_goal_ou_sem_pose_fica_parado(ros):
    node, state = make_ctrl_node(ros)
    node.step()                                            # sem nada
    state['subscribers']['pf/pose'].callback(pose_stamped(0, 0, 0))
    node.step()                                            # pose mas sem goal
    assert cmds(state) == [(0.0, 0.0), (0.0, 0.0)]


def test_ctrl_pose_velha_para_o_robo(ros):
    node, state = make_ctrl_node(ros, {'route': [[2.0, 0.0]], 'wait_spread': False})
    state['subscribers']['pf/pose'].callback(pose_stamped(0, 0, 0))
    node.step()
    assert cmds(state)[-1][0] > 0                          # andando
    state['now'] += 0.6                                    # pose parou de chegar
    node.step()
    assert cmds(state)[-1] == (0.0, 0.0)                   # parou


def test_ctrl_espera_o_filtro_convergir(ros):
    node, state = make_ctrl_node(ros, {'route': [[2.0, 0.0]]})
    subs = state['subscribers']
    subs['pf/pose'].callback(pose_stamped(0, 0, 0))
    node.step()                                            # sem spread ainda
    subs['pf/spread'].callback(fr.Vector3(0.4, 0.4, 0.2))
    node.step()                                            # espalhado demais
    assert node.state == 'AGUARDANDO' and cmds(state) == [(0.0, 0.0)] * 2
    subs['pf/spread'].callback(fr.Vector3(0.1, 0.1, 0.05))
    node.step()                                            # convergiu
    assert node.state == 'INDO' and cmds(state)[-1][0] > 0


def test_ctrl_spread_alto_no_caminho_nao_para(ros):
    # uma vez INDO, o spread não é mais checado (o problema da linha 96)
    node, state = make_ctrl_node(ros, {'route': [[3.0, 0.0]]})
    subs = state['subscribers']
    subs['pf/pose'].callback(pose_stamped(0, 0, 0))
    subs['pf/spread'].callback(fr.Vector3(0.05, 0.05, 0.02))
    node.step()
    subs['pf/spread'].callback(fr.Vector3(0.5, 0.5, 0.3))
    node.step()
    assert node.state == 'INDO' and cmds(state)[-1][0] > 0


def test_ctrl_goal_simples_chega_e_avisa(ros):
    node, state = make_ctrl_node(ros)
    state['subscribers']['goal'].callback(pose_stamped(2.0, 1.0, 0.0))  # o do roadmap
    path = drive(node, state, (0.0, 0.0, 0.0))
    assert node.state == 'CHEGOU'
    assert np.hypot(path[-1][0] - 2.0, path[-1][1] - 1.0) < 0.10
    assert [m.data for m in state['publishers']['goal_reached'].sent] == [True]
    node.step()
    assert cmds(state)[-1] == (0.0, 0.0)                   # parado depois de chegar


def test_ctrl_rota_G2_atravessa_a_porta(ros):
    rota = [[4.3, 1.6], [5.7, 1.6], [8.5, 0.5]]
    node, state = make_ctrl_node(ros, {'route': rota})
    path = drive(node, state, (0.0, 0.0, 0.0))
    assert node.state == 'CHEGOU' and node.goals == []
    assert np.hypot(path[-1][0] - 8.5, path[-1][1] - 0.5) < 0.10
    # cruzou x = 5 dentro do vão da porta (y 1,0..2,2), com folga de 0,25 m
    k = np.argmax(path[:, 0] >= 5.0)
    assert 1.25 <= path[k, 1] <= 1.95
    texto = '\n'.join(m for _, m in state['log'])
    assert 'AGUARDANDO -> INDO' in texto and 'INDO -> CHEGOU' in texto


def test_ctrl_linha_de_base_com_pose_real(ros):
    node, state = make_ctrl_node(ros, {'pose_topic': 'ground_truth/pose',
                                       'wait_spread': False, 'route': [[-1.0, 9.0]]})
    drive(node, state, (0.0, 0.0, 0.0), spread=None, pose_topic='ground_truth/pose')
    assert node.state == 'CHEGOU'


def test_ctrl_goal_novo_substitui_rota(ros):
    node, state = make_ctrl_node(ros, {'route': [[5, 5], [6, 6]]})
    state['subscribers']['goal'].callback(pose_stamped(1.0, 0.0, 0.0))
    assert node.goals == [[1.0, 0.0]]


def test_ctrl_shutdown_para_o_robo(ros):
    node, state = make_ctrl_node(ros)
    state['shutdown_hooks'][0]()
    assert cmds(state) == [(0.0, 0.0)]


def test_ctrl_main(ros, monkeypatch):
    ros.install()
    mod = load_script('go_to_point_node')
    rodou = []
    monkeypatch.setattr(mod.GoToPointNode, 'run', lambda self: rodou.append(True))
    mod.main()
    assert rodou == [True]


# =========================================================== evaluator_node ===

def make_eval_node(ros, tmp_path, params=None):
    p = {'csv_path': str(tmp_path / 'saida' / 'run.csv')}
    p.update(params or {})
    state = ros.install(params=p)
    node = load_script('evaluator_node').EvaluatorNode()
    return node, state


def model_states(poses, names=('ground_plane', 'ambiente', 'p3dx')):
    m = fr.ModelStates(name=list(names))
    for x, y, th in poses:
        p = fr.Pose()
        p.position.x, p.position.y = x, y
        p.orientation = quat(th)
        m.pose.append(p)
    return m


def read_csv(node):
    node.close()
    import csv
    with open(node.csv_path) as f:
        return list(csv.DictReader(f))


def test_eval_cria_csv_com_cabecalho(ros, tmp_path):
    node, state = make_eval_node(ros, tmp_path)
    assert read_csv(node) == []
    with open(node.csv_path) as f:
        assert f.readline().strip() == 't,fonte,x,y,th,x_real,y_real,th_real'
    assert set(state['subscribers']) == {'gazebo/model_states', 'pf/pose', 'amcl_pose', 'goal_reached'}
    assert state['warnings'] == []


def test_eval_nome_automatico(ros, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    node, _ = make_eval_node(ros, tmp_path, {'csv_path': ''})
    assert os.path.basename(node.csv_path).startswith('run_')
    pasta = os.path.dirname(node.csv_path)
    assert os.path.basename(pasta) == 'pf_nav_results'
    assert os.path.samefile(os.path.dirname(pasta), str(tmp_path))
    node.close()


def test_eval_truth_acha_o_robo_pelo_nome(ros, tmp_path):
    node, _ = make_eval_node(ros, tmp_path)
    node.cb_truth(model_states([(0, 0, 0), (0, 0, 0), (1.5, -0.5, 0.7)]))
    assert np.allclose(node.truth, (1.5, -0.5, 0.7))
    assert node.robot_index == 2


def test_eval_truth_robo_com_outro_nome_avisa(ros, tmp_path):
    node, state = make_eval_node(ros, tmp_path, {'robot_name': 'pioneer3dx'})
    node.cb_truth(model_states([(0, 0, 0)] * 3))
    assert node.truth is None
    avisos = [m for lvl, m in state['log'] if lvl == 'warn']
    assert avisos and 'p3dx' in avisos[0]      # mostra os nomes que existem
    node.close()


def test_eval_ground_truth_limitado_a_20hz(ros, tmp_path):
    node, state = make_eval_node(ros, tmp_path)
    for k in range(1000):                          # 1 s de model_states a 1000 Hz
        state['now'] = 100.0 + k * 0.001
        node.cb_truth(model_states([(0, 0, 0), (0, 0, 0), (k * 0.001, 0, 0)]))
    sent = state['publishers']['ground_truth/pose'].sent
    assert 18 <= len(sent) <= 21
    assert sent[-1].header.frame_id == 'map'
    assert sent[-1].pose.position.x > 0.9
    node.close()


def test_eval_grava_pf_amcl_e_chegada(ros, tmp_path):
    node, state = make_eval_node(ros, tmp_path)
    node.cb_pf(pose_stamped(9, 9, 0))              # sem pose real ainda: ignorado
    node.cb_truth(model_states([(0, 0, 0), (0, 0, 0), (1.0, 2.0, 0.3)]))
    m = pose_stamped(1.05, 1.98, 0.31)
    m.header.stamp = fr.Time(12.5)
    node.cb_pf(m)
    a = fr.PoseWithCovarianceStamped()
    a.header.stamp = fr.Time(12.6)
    a.pose.pose.position.x, a.pose.pose.position.y = 0.9, 2.1
    a.pose.pose.orientation = quat(0.25)
    node.cb_amcl(a)
    node.cb_reached(fr.Bool(False))                # False não grava
    node.cb_reached(fr.Bool(True))
    rows = read_csv(node)
    assert [r['fonte'] for r in rows] == ['pf', 'amcl', 'chegou']
    pf, amcl, chegou = rows
    assert float(pf['t']) == 12.5
    assert np.allclose([float(pf[k]) for k in ('x', 'y', 'th')], (1.05, 1.98, 0.31))
    assert np.allclose([float(amcl[k]) for k in ('x', 'y', 'th')], (0.9, 2.1, 0.25))
    assert np.allclose([float(pf[k]) for k in ('x_real', 'y_real', 'th_real')], (1.0, 2.0, 0.3))
    assert chegou['x'] == '' and float(chegou['x_real']) == 1.0


def test_eval_shutdown_fecha_o_arquivo(ros, tmp_path):
    node, state = make_eval_node(ros, tmp_path)
    node.cb_truth(model_states([(0, 0, 0), (0, 0, 0), (1.0, 2.0, 0.3)]))
    node.cb_pf(pose_stamped(1, 2, 0.3))
    state['shutdown_hooks'][0]()
    state['shutdown_hooks'][0]()                   # 2x não quebra
    assert node.csv_file.closed
    with open(node.csv_path) as f:
        assert len(f.readlines()) == 2             # cabeçalho + 1 linha, nada perdido


def test_pf_construtor_loga_mapa_laser_e_pronto(ros):
    _, state = make_pf_node(ros)
    texto = '\n'.join(m for _, m in state['log'])
    assert '80 x 60' in texto
    assert 'laser' in texto and '5.0' in texto
    assert 'pronto' in texto
