#!/usr/bin/env python3
"""Nó avaliador: /gazebo/model_states + /pf/pose -> CSV e /ground_truth/pose (Fase 3)."""
import csv
import os
import threading
import time

import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Bool

from pf_nav.geometry import yaw_from_quat

CSV_HEADER = ['t', 'fonte', 'x', 'y', 'th', 'x_real', 'y_real', 'th_real']


class EvaluatorNode:
    def __init__(self):
        # --- 1. parâmetros ---
        self.robot_name = rospy.get_param('~robot_name', 'p3dx')     # nome no /gazebo/model_states
        self.gt_rate = rospy.get_param('~gt_rate', 20.0)              # Hz máx. do /ground_truth/pose
        self.map_frame = rospy.get_param('~map_frame', 'map')
        csv_path = rospy.get_param('~csv_path', '')                   # '' = nome automático

        # --- 2. abrir o CSV ---
        if not csv_path:
            pasta = os.path.expanduser('~/pf_nav_results')
            csv_path = os.path.join(pasta, time.strftime('run_%Y%m%d_%H%M%S.csv'))
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        self.csv_path = csv_path
        self.csv_file = open(csv_path, 'w', newline='')
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(CSV_HEADER)
        self.file_lock = threading.Lock()   # callbacks em threads diferentes escrevem no mesmo arquivo

        # --- 3. estado do nó ---
        self.truth = None           # pose real mais recente (x, y, theta)
        self.robot_index = None     # posição do robô na lista do model_states (descoberta 1x)
        self.last_gt_pub = 0.0      # quando o /ground_truth/pose foi publicado pela última vez (s)
        self.n_rows = 0             # linhas gravadas (para o log de encerramento)

        # --- 4. publisher ---
        self.pub_gt = rospy.Publisher('ground_truth/pose', PoseStamped, queue_size=1)

        # --- 5. subscribers (sempre por último) ---
        self.sub_truth = rospy.Subscriber('gazebo/model_states', ModelStates, self.cb_truth, queue_size=1)
        self.sub_pf = rospy.Subscriber('pf/pose', PoseStamped, self.cb_pf, queue_size=10)
        self.sub_amcl = rospy.Subscriber('amcl_pose', PoseWithCovarianceStamped, self.cb_amcl, queue_size=10)
        self.sub_reached = rospy.Subscriber('goal_reached', Bool, self.cb_reached, queue_size=10)

        # --- 6. fechar o CSV ao encerrar (senão as últimas linhas se perdem) ---
        rospy.on_shutdown(self.close)

        rospy.loginfo('eval: gravando em %s (robô "%s")', self.csv_path, self.robot_name)

    # ------------------------------------------------------------ callbacks ---

    def cb_truth(self, msg):
        if self.robot_index is None:
            if self.robot_name in msg.name:
                self.robot_index = msg.name.index(self.robot_name)
            else:
                rospy.logwarn_throttle(5.0, 'eval: robô "%s" não encontrado; modelos: %s', self.robot_name, list(msg.name))
                return
        
        p = msg.pose[self.robot_index]
        x, y, th = p.position.x, p.position.y, yaw_from_quat(p.orientation)
        self.truth = (x, y, th)
        agora = rospy.Time.now().to_sec()
        if agora - self.last_gt_pub >= 1.0 / self.gt_rate:
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = self.map_frame
            pose.pose = p
            self.pub_gt.publish(pose)
            self.last_gt_pub = agora


    def cb_pf(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        th = yaw_from_quat(msg.pose.orientation)
        t = msg.header.stamp.to_sec()
        self.write_row(t, 'pf', (x, y, th))

    def cb_amcl(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        th = yaw_from_quat(msg.pose.pose.orientation)
        t = msg.header.stamp.to_sec()
        self.write_row(t, 'amcl', (x, y, th))

    def cb_reached(self, msg):
        if msg.data:
            t = rospy.Time.now().to_sec()
            self.write_row(t, 'chegou', None)
            rospy.loginfo('eval: goal alcançado')

    # ---------------------------------------------------------------- CSV ---

    def write_row(self, t, fonte, est):
        """Grava uma linha: instante, fonte ('pf', 'amcl', 'chegou'), estimativa e pose real.

        `est` é (x, y, theta) ou None (no caso de 'chegou'). Sem pose real ainda, não grava.
        """
        if self.truth is None:
            return
        x, y, th = est if est is not None else ('', '', '')
        with self.file_lock:
            self.writer.writerow([t, fonte, x, y, th, *self.truth])
            self.n_rows += 1

    def close(self):
        with self.file_lock:
            if not self.csv_file.closed:
                self.csv_file.close()
                rospy.loginfo('eval: %d linhas salvas em %s', self.n_rows, self.csv_path)


def main():
    rospy.init_node('evaluator')
    EvaluatorNode()
    rospy.spin()


if __name__ == '__main__':
    main()
