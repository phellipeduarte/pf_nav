#!/usr/bin/env python3
"""Nó do controlador go-to-point: /pf/pose + /goal -> /cmd_vel (Fase 4)."""
import rospy
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from std_msgs.msg import Bool

from pf_nav.controller import GoToPointController, PathFollowingController
from pf_nav.geometry import yaw_from_quat


class GoToPointNode:
    def __init__(self):
        # --- 1. parâmetros (config/controller.yaml) ---
        # lei de controle
        self.k_rho = rospy.get_param('~k_rho', 0.5)
        self.k_alpha = rospy.get_param('~k_alpha', 1.5)
        self.v_max = rospy.get_param('~v_max', 0.4)
        self.w_max = rospy.get_param('~w_max', 1.0)
        self.tol = rospy.get_param('~tol', 0.10)
        self.lookahead = rospy.get_param('~lookahead', 0.60)

        # laço
        self.rate = rospy.get_param('~rate', 10.0)

        # de onde vem a pose
        self.pose_topic = rospy.get_param('~pose_topic', 'pf/pose')
        self.pose_timeout = rospy.get_param('~pose_timeout', 0.5)

        # confiança no filtro
        self.wait_spread = rospy.get_param('~wait_spread', True)
        self.max_spread = rospy.get_param('~max_spread', 0.15)

        # rota
        self.route = rospy.get_param('~route', [])

        # --- 2. o controlador (pf_nav) ---
        self.ctrl = GoToPointController(self.k_rho, self.k_alpha, self.v_max, self.w_max, self.tol)
        self.path_ctrl = PathFollowingController(
            self.v_max, self.w_max, self.lookahead, self.tol)

        # --- 3. estado do nó (os callbacks guardam, o run() lê) ---
        self.pose = None                # última pose recebida (x, y, theta)
        self.pose_time = None           # quando ela chegou (rospy.Time)
        self.spread = None              # último (sigma_x, sigma_y) do filtro
        self.goals = [list(p) for p in self.route]   # indica se ainda há uma rota ativa
        self.route_mode = bool(self.goals)
        self.state = 'AGUARDANDO'       # 'AGUARDANDO', 'INDO' ou 'CHEGOU'

        # --- 4. publishers ---
        self.pub_cmd = rospy.Publisher('cmd_vel', Twist, queue_size=1)
        self.pub_reached = rospy.Publisher('goal_reached', Bool, queue_size=1)

        # --- 5. subscribers (sempre por último) ---
        self.sub_pose = rospy.Subscriber(self.pose_topic, PoseStamped, self.cb_pose, queue_size=1)
        self.sub_goal = rospy.Subscriber('goal', PoseStamped, self.cb_goal, queue_size=1)
        self.sub_spread = rospy.Subscriber('pf/spread', Vector3, self.cb_spread, queue_size=1)

        # --- 6. parar o robô quando o nó for fechado (Ctrl+C) ---
        rospy.on_shutdown(self.stop)

        rospy.loginfo('ctrl: pronto, pose de "%s", %d pontos na rota', self.pose_topic, len(self.goals))

    # ------------------------------------------------------------ callbacks ---

    def cb_pose(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        th = yaw_from_quat(msg.pose.orientation)
        self.pose = (x, y, th)
        self.pose_time = rospy.Time.now()

    def cb_goal(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        self.goals = [[x, y]]
        self.route_mode = False
        self.state = 'AGUARDANDO'
        rospy.loginfo('ctrl: novo goal (%.2f, %.2f)', x, y)

    def cb_spread(self, msg):
        self.spread = (msg.x, msg.y)

    # ------------------------------------------------------------------ ação ---

    def stop(self):
        self.pub_cmd.publish(Twist())

    def run(self):
        rate = rospy.Rate(self.rate)
        while not rospy.is_shutdown():
            self.step()
            rate.sleep()

    def step(self):

        if (not self.goals) or (self.pose is None) or ((rospy.Time.now() - self.pose_time).to_sec() > self.pose_timeout):
            self.stop()
            return
        
        if self.state == 'AGUARDANDO':
            filtro_confiavel = (self.spread is not None
                                and self.spread[0] < self.max_spread
                                and self.spread[1] < self.max_spread)
            if (not self.wait_spread) or filtro_confiavel:
                self.set_state('INDO')      # e já segue para o bloco INDO neste ciclo
            else:
                self.stop()
                return
            
        if self.state == 'INDO':
            if self.route_mode:
                v, w, chegou = self.path_ctrl.compute(self.pose, self.route)
            else:
                v, w, chegou = self.ctrl.compute(self.pose, self.goals[0])

            if chegou:
                if self.route_mode:
                    self.goals = []
                else:
                    self.goals.pop(0)
                rospy.loginfo('ctrl: chegou ao goal, v=%.2f m/s, w=%.2f rad/s', v, w)
                self.set_state('CHEGOU')
                self.pub_reached.publish(Bool(data=True))

            else:
                cmd = Twist()
                cmd.linear.x = v
                cmd.angular.z = w
                self.pub_cmd.publish(cmd)

    def set_state(self, new):
        if new != self.state:
            rospy.loginfo('ctrl: %s -> %s', self.state, new)
            self.state = new

def main():
    rospy.init_node('go_to_point')
    GoToPointNode().run()


if __name__ == '__main__':
    main()