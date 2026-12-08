"""Confere o urdf/p3dx.urdf e se os nomes batem com os launches, YAMLs e nós.

Não substitui abrir no Gazebo: só pega inconsistências de nome e estrutura.
"""
import os
import re
import xml.etree.ElementTree as ET

import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return f.read()


@pytest.fixture(scope='module')
def urdf():
    return ET.parse(os.path.join(ROOT, 'urdf', 'p3dx.urdf')).getroot()


def plugin(urdf, filename):
    return next(p for p in urdf.iter('plugin') if p.get('filename') == filename)


def test_arvore_valida(urdf):
    links = {l.get('name') for l in urdf.findall('link')}
    joints = urdf.findall('joint')
    filhos = [j.find('child').get('link') for j in joints]
    pais = [j.find('parent').get('link') for j in joints]
    assert links - set(filhos) == {'base_footprint'}       # uma raiz só
    assert len(filhos) == len(set(filhos))                 # cada link tem um pai
    assert set(pais + filhos) <= links


def test_links_com_massa_tem_inercia_positiva(urdf):
    for link in urdf.findall('link'):
        ine = link.find('inertial')
        if ine is None:
            continue
        assert float(ine.find('mass').get('value')) > 0
        i = ine.find('inertia')
        assert all(float(i.get(k)) > 0 for k in ('ixx', 'iyy', 'izz'))


def test_diff_drive_usa_juntas_que_existem(urdf):
    dd = plugin(urdf, 'libgazebo_ros_diff_drive.so')
    juntas = {j.get('name'): j for j in urdf.findall('joint')}
    for k in ('leftJoint', 'rightJoint'):
        assert juntas[dd.find(k).text].get('type') == 'continuous'


def test_diff_drive_geometria_bate_com_as_rodas(urdf):
    dd = plugin(urdf, 'libgazebo_ros_diff_drive.so')
    juntas = {j.get('name'): j for j in urdf.findall('joint')}
    yl = float(juntas['left_wheel_joint'].find('origin').get('xyz').split()[1])
    yr = float(juntas['right_wheel_joint'].find('origin').get('xyz').split()[1])
    assert float(dd.find('wheelSeparation').text) == pytest.approx(yl - yr)
    raio = float(urdf.find("link[@name='left_wheel']/collision/geometry/cylinder").get('radius'))
    assert float(dd.find('wheelDiameter').text) == pytest.approx(2 * raio)
    # base_link na altura do eixo: a roda encosta no chão
    z = float(urdf.find("joint[@name='base_footprint_joint']/origin").get('xyz').split()[2])
    assert z == pytest.approx(raio)


def test_odometria_por_encoder(urdf):
    # 'world' copiaria a pose perfeita do Gazebo: o filtro não teria o que corrigir
    assert plugin(urdf, 'libgazebo_ros_diff_drive.so').find('odometrySource').text == 'encoder'


def test_topicos_e_frames_batem_com_os_nos(urdf):
    dd = plugin(urdf, 'libgazebo_ros_diff_drive.so')
    laser = plugin(urdf, 'libgazebo_ros_laser.so')
    assert dd.find('commandTopic').text == 'cmd_vel'        # go_to_point publica 'cmd_vel'
    assert dd.find('odometryTopic').text == 'odom'          # particle_filter assina 'odom'
    assert laser.find('topicName').text == 'scan'           # particle_filter assina 'scan'
    links = {l.get('name') for l in urdf.findall('link')}
    assert laser.find('frameName').text in links
    assert 'base_link' in links                             # base_frame do pf.yaml
    assert re.search(r"^base_frame:\s*base_link", read('config', 'pf.yaml'), re.M)


def test_laser_alcance_e_campo_de_visao(urdf):
    ray = urdf.find(".//sensor[@type='ray']/ray")
    h = ray.find('scan/horizontal')
    assert int(h.find('samples').text) >= 30                # n_beams do pf.yaml
    assert float(h.find('max_angle').text) > 0 > float(h.find('min_angle').text)
    assert float(ray.find('range/max').text) >= 5.0


def test_laser_em_cima_do_corpo_e_a_frente(urdf):
    xyz = [float(v) for v in urdf.find("joint[@name='laser_joint']/origin").get('xyz').split()]
    assert xyz[0] > 0 and xyz[2] > 0


def test_sim_launch_usa_este_urdf_e_o_nome_do_evaluator():
    sim = read('launch', 'sim.launch')
    assert '$(find pf_nav)/urdf/p3dx.urdf' in sim
    nome = re.search(r'<arg name="robot_name" default="([^"]+)"', sim).group(1)
    ev = read('scripts', 'evaluator_node.py')
    assert "rospy.get_param('~robot_name', '%s')" % nome in ev
    for launch in ('amcl.launch', 'full.launch'):
        assert '<arg name="robot_name" default="%s"/>' % nome in read('launch', launch)


@pytest.mark.parametrize('nome', ['sim', 'mapping', 'localization', 'amcl', 'full'])
def test_launches_sao_xml_valido(nome):
    ET.parse(os.path.join(ROOT, 'launch', nome + '.launch'))


# ------------------------------------- filtro x controlador: não travar ---

def _yaml_list(texto, chave):
    import re
    m = re.search(r'^%s:\s*\[([^\]]*)\]' % chave, texto, re.M)
    return [float(v) for v in m.group(1).split(',')]


def _yaml_float(texto, chave):
    import re
    return float(re.search(r'^%s:\s*([-\d.]+)' % chave, texto, re.M).group(1))


def test_nuvem_inicial_menor_que_o_limite_do_controlador():
    # O controlador só anda com spread < max_spread, e o filtro só encolhe a
    # nuvem com o robô andando: se a nuvem NASCER maior, os dois travam.
    pf = read('config', 'pf.yaml')
    ctrl = read('config', 'controller.yaml')
    sx, sy, _ = _yaml_list(pf, 'init_std')
    max_spread = _yaml_float(ctrl, 'max_spread')
    assert max(sx, sy) * 1.2 < max_spread    # 20% de folga: a amostra varia um pouco


def test_amcl_comeca_com_a_mesma_incerteza_do_filtro():
    import re
    sx, sy, sth = _yaml_list(read('config', 'pf.yaml'), 'init_std')
    amcl = read('launch', 'amcl.launch')
    cov = {k: float(re.search(r'name="initial_cov_%s" value="([\d.]+)"' % k, amcl).group(1))
           for k in ('xx', 'yy', 'aa')}
    assert cov['xx'] == pytest.approx(sx ** 2) and cov['yy'] == pytest.approx(sy ** 2)
    assert cov['aa'] == pytest.approx(sth ** 2)
