cmake_minimum_required(VERSION 3.0.2)
project(pf_nav)

# Pacotes ROS que os nós importam (numpy/scipy e os pacotes usados só nos
# launches ficam apenas no package.xml).
find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  gazebo_msgs
  tf2_ros
)

# Lê o setup.py e expõe src/pf_nav como o módulo Python "pf_nav".
# Precisa vir ANTES do catkin_package().
catkin_python_setup()

catkin_package()

# Nós executáveis (rosrun pf_nav <arquivo>.py)
catkin_install_python(PROGRAMS
  scripts/particle_filter_node.py
  scripts/go_to_point_node.py
  scripts/evaluator_node.py
  scripts/analyze_results.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
