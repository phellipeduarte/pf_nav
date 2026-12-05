# O pytest lê este arquivo automaticamente antes dos testes.
# Ele coloca src/ no caminho de import para que "import pf_nav" funcione
# no PC (sem catkin) e também na VM (onde já funcionaria após o source).
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
