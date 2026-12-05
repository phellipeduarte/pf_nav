# Não rode este arquivo diretamente (nada de "python setup.py install").
# Quem o usa é o catkin_make, por causa do catkin_python_setup() no CMakeLists.txt.
# Ele expõe src/pf_nav como o pacote Python "pf_nav", para os nós fazerem
#   from pf_nav.particle_filter import ParticleFilter
from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=['pf_nav'],
    package_dir={'': 'src'},
))
