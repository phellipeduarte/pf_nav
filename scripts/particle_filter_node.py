#!/usr/bin/env python3
"""Nó do filtro de partículas: /odom + /scan + /map -> /pf/pose, /pf/particles, /pf/spread (Fase 2)."""

import threading
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import (Pose, PoseArray, PoseStamped,
                               PoseWithCovarianceStamped, Quaternion, TransformStamped, Vector3)
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan

from pf_nav.geometry import map_to_odom, quat_from_yaw, wrap_angle, yaw_from_quat
from pf_nav.map_utils import OccupancyMap
from pf_nav.motion_model import odometry_delta
from pf_nav.particle_filter import ParticleFilter
from pf_nav.sensor_model import LikelihoodFieldModel

class ParticleFilterNode:
    def __init__(self):
        # --- 1. parâmetros (config/pf.yaml) ---
        # filtro
        self.n_particles = rospy.get_param('~n_particles', 500)
        self.seed = rospy.get_param('~seed', 0)

        # modelo de movimento
        self.alphas = rospy.get_param('~alphas', [0.05, 0.05, 0.05, 0.05])

        # modelo de sensor
        self.sigma_hit = rospy.get_param('~sigma_hit', 0.1)
        self.z_hit = rospy.get_param('~z_hit', 0.9)
        self.z_rand = rospy.get_param('~z_rand', 0.1)
        self.n_beams = rospy.get_param('~n_beams', 30)

        # quando corrigir
        self.update_min_d = rospy.get_param('~update_min_d', 0.05)
        self.update_min_a = rospy.get_param('~update_min_a', 0.1)

        # inicialização
        self.init_pose = rospy.get_param('~init_pose', [0.0, 0.0, 0.0])
        self.init_std = rospy.get_param('~init_std', [0.1, 0.1, 0.05])

        # frames
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.map_frame = rospy.get_param('~map_frame', 'map')
        self.odom_frame = rospy.get_param('~odom_frame', 'odom')

        # TF map -> odom (para o RViz desenhar o robô na pose ESTIMADA, como o AMCL faz)
        self.publish_tf = rospy.get_param('~publish_tf', True)
        self.transform_tolerance = rospy.get_param('~transform_tolerance', 0.1)   # s

        # --- 2. esperar o mapa ---
        rospy.loginfo('pf: esperando o mapa...')
        map_msg = rospy.wait_for_message('map', OccupancyGrid)

        omap = OccupancyMap(map_msg.info, map_msg.data)

        rospy.loginfo('pf: mapa %d x %d, resolução %.3f m', omap.width, omap.height, omap.res)

         # --- 3. esperar o scan ---
        rospy.loginfo('pf: esperando o scan...')
        scan_msg = rospy.wait_for_message('scan', LaserScan)

        max_range = scan_msg.range_max
        laser_frame = scan_msg.header.frame_id

        rospy.loginfo('pf: laser "%s", alcance %.1f m', laser_frame, max_range)

        # --- 4. offset do laser (TF) ---
        tf_buffer = tf2_ros.Buffer()
        tf_listener = tf2_ros.TransformListener(tf_buffer)
        t = tf_buffer.lookup_transform(self.base_frame, laser_frame, rospy.Time(0), rospy.Duration(5.0))

        lx, ly, lth = t.transform.translation.x, t.transform.translation.y, yaw_from_quat(t.transform.rotation)
        laser_offset = (lx, ly, lth)

        rospy.loginfo('pf: laser_offset = (%.3f, %.3f, %.3f)', *laser_offset)

        # --- 5. criar o filtro de partículas ---
        self.rng = np.random.default_rng(self.seed)

        sensor = LikelihoodFieldModel(omap, self.sigma_hit, self.z_hit, self.z_rand, max_range)

        self.pf = ParticleFilter(self.n_particles, self.alphas, sensor, self.rng, laser_offset)
        self.pf.init_gaussian(self.init_pose, self.init_std)

        # --- 6. estado do nó (lido e atualizado pelos callbacks) ---
        self.odom = None                
        self.odom_at_update = None      
        self.lock = threading.Lock()   

        # --- 7. publishers ---
        self.pub_pose = rospy.Publisher('pf/pose', PoseStamped, queue_size=1)
        self.pub_particles = rospy.Publisher('pf/particles', PoseArray, queue_size=1)
        self.pub_spread = rospy.Publisher('pf/spread', Vector3, queue_size=1)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster() if self.publish_tf else None

        # --- 8. subscribers (sempre por último) ---
        self.sub_odom = rospy.Subscriber('odom', Odometry, self.cb_odom, queue_size=50)
        self.sub_scan = rospy.Subscriber('scan', LaserScan, self.cb_scan, queue_size=1)
        self.sub_initialpose = rospy.Subscriber('initialpose', PoseWithCovarianceStamped, self.cb_initialpose, queue_size=1)

        rospy.loginfo('pf: pronto, %d partículas', self.n_particles)

    # ------------------------------------------------------------ callbacks ---

    def cb_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        th = yaw_from_quat(msg.pose.pose.orientation)
        self.odom = (x, y, th)

    def cb_scan(self, msg):
        odom = self.odom

        if odom is None:
            return
        
        if self.odom_at_update is None:
            self.odom_at_update = odom
            return
        
        d = np.hypot(odom[0] - self.odom_at_update[0], odom[1] - self.odom_at_update[1])
        a = abs(wrap_angle(odom[2] - self.odom_at_update[2]))
        moved = (d >= self.update_min_d) or (a >= self.update_min_a)

        if moved:
            # --- Parte B: escolher os feixes ---
            ranges = np.asarray(msg.ranges, dtype=float)
            angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
            idx = np.linspace(0, len(ranges) - 1, self.n_beams).astype(int)   # n_beams espalhados
            r = ranges[idx]
            ang = angles[idx]
            ok = np.isfinite(r) & (r >= msg.range_min) & (r < msg.range_max)  # sem inf/nan
            r = r[ok]
            ang = ang[ok]

            # --- Parte C: rodar o filtro ---
            with self.lock:
                self.pf.predict(odometry_delta(self.odom_at_update, odom))

                t0 = time.perf_counter()
                self.pf.update(r, ang)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                resampled = self.pf.resample_if_needed()

            self.odom_at_update = odom

            rospy.loginfo('pf: update %.1f ms, %d feixes, reamostrou=%s', dt_ms, len(r), resampled)


        # --- Parte D: publicar (SEMPRE, tendo corrigido ou não) ---
        self.publish_all(msg.header.stamp)

    def publish_all(self, stamp):
        with self.lock:
            x, y, th = self.pf.estimate()
            sx, sy, sth = self.pf.spread()
            P = self.pf.P.copy()
            odom_ref = self.odom_at_update   # a estimativa vale para esta odometria
        self.publish_pose(x, y, th, stamp)
        self.publish_spread(sx, sy, sth)
        self.publish_particles(P, stamp)
        self.publish_map_to_odom((x, y, th), odom_ref, stamp)

    def publish_map_to_odom(self, est, odom_ref, stamp):
        """TF map -> odom = estimativa ∘ odometria⁻¹ (o que o AMCL publica).

        Com ele, o RViz desenha o robô e o laser na pose ESTIMADA pelo filtro:
        laser em cima das paredes do mapa = filtro certo.
        """
        if self.tf_broadcaster is None or odom_ref is None:
            return
        tx, ty, tth = map_to_odom(est, odom_ref)
        t = TransformStamped()
        # carimbo um pouco no futuro: o TF continua válido até a próxima correção
        # (sem isso o RViz reclama de "extrapolation into the future")
        t.header.stamp = stamp + rospy.Duration(self.transform_tolerance)
        t.header.frame_id = self.map_frame
        t.child_frame_id = self.odom_frame
        t.transform.translation.x = tx
        t.transform.translation.y = ty
        t.transform.translation.z = 0.0
        t.transform.rotation = Quaternion(*quat_from_yaw(tth))
        self.tf_broadcaster.sendTransform(t)

    def publish_pose(self, x, y, th, stamp):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = 0.0
        msg.pose.orientation = Quaternion(*quat_from_yaw(th))
        self.pub_pose.publish(msg)

    def publish_spread(self, sx, sy, sth):
        msg = Vector3()
        msg.x = sx
        msg.y = sy
        msg.z = sth
        self.pub_spread.publish(msg)

    def publish_particles(self, P, stamp):
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        for x, y, th in P:
            p = Pose()
            p.position.x = x
            p.position.y = y
            p.position.z = 0.0
            p.orientation = Quaternion(*quat_from_yaw(th))
            msg.poses.append(p)
        self.pub_particles.publish(msg)

    def cb_initialpose(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        th = yaw_from_quat(msg.pose.pose.orientation)

        with self.lock:
            self.pf.init_gaussian((x, y, th), self.init_std)
            self.odom_at_update = self.odom
        rospy.loginfo('pf: reiniciado em (%.2f, %.2f, %.2f)', x, y, th)

def main():
    rospy.init_node('particle_filter_node')
    node = ParticleFilterNode()
    rospy.spin()

if __name__ == '__main__':
    main()
