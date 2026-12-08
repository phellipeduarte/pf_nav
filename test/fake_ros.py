"""ROS "de mentira" para testar os nós no PC, sem ROS instalado.

Imita só o pedaço do rospy / tf2_ros / mensagens que os nós usam:
  - mensagens com os mesmos campos (e valores padrão) das do ROS;
  - rospy.get_param lê de um dicionário;
  - rospy.wait_for_message devolve mensagens preparadas pelo teste;
  - Publisher guarda tudo que foi publicado (pub.sent);
  - Subscriber guarda o callback (rospy.subscribers[topico]) para o teste chamar;
  - tf2_ros.Buffer.lookup_transform devolve um TF preparado pelo teste.

Uso (ver test_nodes.py): install(params, messages, tf) -> injeta os módulos
falsos em sys.modules; depois é só importar o script do nó.
"""
import sys
import types


# ------------------------------------------------------------- mensagens ---

def _msg(name, fields):
    """Cria uma classe de mensagem com campos (nome, fábrica do padrão)."""
    def __init__(self, *args, **kwargs):
        for (fname, default), value in zip(fields, args):
            setattr(self, fname, value)
        for fname, default in fields[len(args):]:
            setattr(self, fname, kwargs.pop(fname) if fname in kwargs else default())
        if kwargs:
            raise TypeError('%s não tem os campos %s' % (name, list(kwargs)))

    def __setattr__(self, key, value):
        if key not in self.__slots__:
            raise AttributeError('%s não tem o campo "%s"' % (name, key))
        object.__setattr__(self, key, value)

    def __repr__(self):
        return '%s(%s)' % (name, ', '.join('%s=%r' % (f, getattr(self, f)) for f, _ in fields))

    return type(name, (), {'__slots__': [f for f, _ in fields], '__init__': __init__,
                           '__setattr__': __setattr__, '__repr__': __repr__})


class Time:
    def __init__(self, secs=0, nsecs=0):
        self.secs, self.nsecs = secs, nsecs

    @staticmethod
    def now():
        return Time(_state['now'])

    def to_sec(self):
        return self.secs + self.nsecs * 1e-9

    def __sub__(self, other):
        return Duration(self.to_sec() - other.to_sec())

    def __add__(self, other):
        if not isinstance(other, Duration):
            raise TypeError('Time + %s não existe no rospy (só Time + Duration)' % type(other).__name__)
        return Time(self.to_sec() + other.to_sec())

    def __repr__(self):
        return 'Time(%r)' % self.to_sec()


class Duration:
    def __init__(self, secs=0.0):
        self.secs = secs

    def to_sec(self):
        return self.secs


Header = _msg('Header', [('seq', int), ('stamp', Time), ('frame_id', str)])
Point = _msg('Point', [('x', float), ('y', float), ('z', float)])
Vector3 = _msg('Vector3', [('x', float), ('y', float), ('z', float)])
Quaternion = _msg('Quaternion', [('x', float), ('y', float), ('z', float), ('w', float)])
Pose = _msg('Pose', [('position', Point), ('orientation', Quaternion)])
PoseStamped = _msg('PoseStamped', [('header', Header), ('pose', Pose)])
PoseArray = _msg('PoseArray', [('header', Header), ('poses', list)])
PoseWithCovariance = _msg('PoseWithCovariance', [('pose', Pose), ('covariance', lambda: [0.0] * 36)])
PoseWithCovarianceStamped = _msg('PoseWithCovarianceStamped', [('header', Header), ('pose', PoseWithCovariance)])
Twist = _msg('Twist', [('linear', Vector3), ('angular', Vector3)])
TwistWithCovariance = _msg('TwistWithCovariance', [('twist', Twist), ('covariance', lambda: [0.0] * 36)])
Transform = _msg('Transform', [('translation', Vector3), ('rotation', Quaternion)])
TransformStamped = _msg('TransformStamped', [('header', Header), ('child_frame_id', str), ('transform', Transform)])
Odometry = _msg('Odometry', [('header', Header), ('child_frame_id', str),
                             ('pose', PoseWithCovariance), ('twist', TwistWithCovariance)])
LaserScan = _msg('LaserScan', [('header', Header), ('angle_min', float), ('angle_max', float),
                               ('angle_increment', float), ('time_increment', float),
                               ('scan_time', float), ('range_min', float), ('range_max', float),
                               ('ranges', list), ('intensities', list)])
MapMetaData = _msg('MapMetaData', [('map_load_time', Time), ('resolution', float),
                                   ('width', int), ('height', int), ('origin', Pose)])
OccupancyGrid = _msg('OccupancyGrid', [('header', Header), ('info', MapMetaData), ('data', list)])
Bool = _msg('Bool', [('data', bool)])
ModelStates = _msg('ModelStates', [('name', list), ('pose', list), ('twist', list)])


# ----------------------------------------------------------------- rospy ---

_state = {}


class ROSException(Exception):
    pass


class Publisher:
    def __init__(self, topic, msg_type, queue_size=None, latch=False):
        if queue_size is None:
            _state['warnings'].append('Publisher %s sem queue_size' % topic)
        self.topic, self.msg_type, self.sent = topic, msg_type, []
        _state['publishers'][topic] = self

    def publish(self, msg):
        if not isinstance(msg, self.msg_type):
            raise TypeError('publicou %s em %s, que espera %s'
                            % (type(msg).__name__, self.topic, self.msg_type.__name__))
        self.sent.append(msg)


class Subscriber:
    def __init__(self, topic, msg_type, callback, queue_size=None):
        if not callable(callback):
            raise TypeError('callback de %s não é uma função' % topic)
        self.topic, self.msg_type, self.callback = topic, msg_type, callback
        _state['subscribers'][topic] = self


class Rate:
    def __init__(self, hz):
        self.hz = hz

    def sleep(self):
        _state['now'] += 1.0 / self.hz


def _get_param(name, default=None):
    key = name.lstrip('~')
    if key in _state['params']:
        return _state['params'][key]
    if default is None:
        raise KeyError(name)
    return default


def _wait_for_message(topic, msg_type, timeout=None):
    msg = _state['messages'].get(topic.lstrip('/'))
    if msg is None:
        raise ROSException('nenhuma mensagem preparada para "%s"' % topic)
    if not isinstance(msg, msg_type):
        raise TypeError('wait_for_message("%s", %s), mas o tópico tem %s'
                        % (topic, msg_type.__name__, type(msg).__name__))
    return msg


def _log(level):
    def f(fmt, *args):
        _state['log'].append((level, fmt % args if args else fmt))
    return f


# --------------------------------------------------------------- tf2_ros ---

class LookupException(Exception):
    pass


class Buffer:
    def __init__(self, *args, **kwargs):
        _state['tf_buffer_created'] = True

    def lookup_transform(self, target, source, time, timeout=None):
        if not _state.get('tf_listener_created'):
            raise LookupException('Buffer sem TransformListener: nunca recebe nada')
        tf = _state['tf'].get((target, source))
        if tf is None:
            raise LookupException('sem TF de "%s" para "%s" (disponível: %s)'
                                  % (target, source, list(_state['tf'])))
        return tf


class TransformBroadcaster:
    def __init__(self):
        _state['tf_sent'] = []

    def sendTransform(self, t):
        if not isinstance(t, TransformStamped):
            raise TypeError('sendTransform espera TransformStamped')
        _state['tf_sent'].append(t)


class TransformListener:
    def __init__(self, buffer):
        if not isinstance(buffer, Buffer):
            raise TypeError('TransformListener precisa de um tf2_ros.Buffer')
        _state['tf_listener_created'] = True


# --------------------------------------------------------------- instalar ---

def install(params=None, messages=None, tf=None):
    """Põe os módulos falsos em sys.modules e devolve o estado (para inspecionar)."""
    _state.clear()
    _state.update(params=dict(params or {}), messages=dict(messages or {}), tf=dict(tf or {}),
                  publishers={}, subscribers={}, log=[], warnings=[], now=0.0,
                  shutdown_hooks=[], tf_sent=[])

    rospy = types.ModuleType('rospy')
    rospy.init_node = lambda *a, **k: None
    rospy.get_param = _get_param
    rospy.wait_for_message = _wait_for_message
    rospy.Publisher, rospy.Subscriber, rospy.Rate = Publisher, Subscriber, Rate
    rospy.Time, rospy.Duration, rospy.ROSException = Time, Duration, ROSException
    rospy.loginfo, rospy.logwarn, rospy.logerr = _log('info'), _log('warn'), _log('error')
    rospy.loginfo_throttle = lambda period, fmt, *a: _log('info')(fmt, *a)
    rospy.logwarn_throttle = lambda period, fmt, *a: _log('warn')(fmt, *a)
    rospy.on_shutdown = lambda h: _state['shutdown_hooks'].append(h)
    rospy.is_shutdown = lambda: False
    rospy.spin = lambda: None

    tf2 = types.ModuleType('tf2_ros')
    tf2.Buffer, tf2.TransformListener, tf2.LookupException = Buffer, TransformListener, LookupException
    tf2.TransformBroadcaster = TransformBroadcaster

    def msg_module(name, **classes):
        m = types.ModuleType(name)
        for k, v in classes.items():
            setattr(m, k, v)
        return m

    geometry = msg_module('geometry_msgs.msg', Point=Point, Vector3=Vector3, Quaternion=Quaternion,
                          Pose=Pose, PoseStamped=PoseStamped, PoseArray=PoseArray,
                          PoseWithCovariance=PoseWithCovariance,
                          PoseWithCovarianceStamped=PoseWithCovarianceStamped, Twist=Twist,
                          Transform=Transform, TransformStamped=TransformStamped)
    nav = msg_module('nav_msgs.msg', Odometry=Odometry, OccupancyGrid=OccupancyGrid,
                     MapMetaData=MapMetaData)
    sensor = msg_module('sensor_msgs.msg', LaserScan=LaserScan)
    std = msg_module('std_msgs.msg', Header=Header, Bool=Bool)
    gazebo = msg_module('gazebo_msgs.msg', ModelStates=ModelStates)

    for name, mod in [('rospy', rospy), ('tf2_ros', tf2),
                      ('geometry_msgs', types.ModuleType('geometry_msgs')), ('geometry_msgs.msg', geometry),
                      ('nav_msgs', types.ModuleType('nav_msgs')), ('nav_msgs.msg', nav),
                      ('sensor_msgs', types.ModuleType('sensor_msgs')), ('sensor_msgs.msg', sensor),
                      ('std_msgs', types.ModuleType('std_msgs')), ('std_msgs.msg', std),
                      ('gazebo_msgs', types.ModuleType('gazebo_msgs')), ('gazebo_msgs.msg', gazebo)]:
        sys.modules[name] = mod
    return _state
