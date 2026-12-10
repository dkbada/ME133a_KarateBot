'''Interactive neutral-handle manipulation baseline (RViz only).'''
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from visualization_msgs.msg import (
    InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback, Marker)
from karate.wholebody import WholeBodyIK, FEET, LEFT_ON_HANDLE
from karate.swingplanner import READY_SEED, armjoints


def neutral_goal(p):
    # Legacy solver names: cut_s=0 means track the handle origin, not a tip.
    return {'cut': np.asarray(p), 'cut_s': 0.0, 'wcut': 20.0,
            'a': np.array([0., 0., 1.]), 'n': np.array([0., 1., 0.]),
            'face': None}


def initialize(ik):
    K = ik.kin
    q = np.zeros(K.N)
    for side in ('right', 'left'):
        q[[K.index[n] for n in armjoints(side)]] = READY_SEED[side]
        for joint, val in [('hip_pitch', -.15), ('knee', .30), ('ankle_pitch', -.15)]:
            q[K.index[f'{side}_{joint}_joint']] = val
    qnom = q.copy()
    goal = neutral_goal([.32, 0., .90])
    goal['pelvis_z'] = .743
    for _ in range(500):
        q = ik.step(q, .01, goal, qnom)
    return q


def errors(ik, q, target):
    fk = ik.kin.fk_all(q)
    Th = fk.T['sword_handle_link']
    TL = fk.T[ik.hand['left']]
    ph = Th[:3, 3] + LEFT_ON_HANDLE * Th[:3, 2]
    pl = TL[:3, 3] + TL[:3, :3] @ ik.grip['left']
    foot = max(np.linalg.norm(fk.T[f][:3, 3] - ik.feet[f][:3, 3]) for f in FEET)
    tilt = math.degrees(math.acos(np.clip(Th[2, 2], -1., 1.)))
    return np.linalg.norm(Th[:3, 3] - target), np.linalg.norm(ph-pl), foot, tilt


class InteractiveNode(Node):
    def __init__(self):
        super().__init__('interactive_handle')
        xml = self.declare_parameter('robot_description', '').value
        self.ik = WholeBodyIK(xml)
        self.get_logger().info('Initializing neutral two-handed grasp...')
        self.q = initialize(self.ik)
        self.qnom = self.q.copy()
        self.target = self.ik.kin.fk_all(self.q).T['sword_handle_link'][:3, 3].copy()
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.server = InteractiveMarkerServer(self, 'handle_target')
        marker = InteractiveMarker()
        marker.header.frame_id = 'world'
        marker.name = 'handle_goal'
        marker.description = 'Desired handle position'
        marker.scale = .28
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, self.target)
        marker.pose.orientation.w = 1.
        # Small translucent sphere marks the goal independently of the robot.
        sphere = Marker()
        sphere.type = Marker.SPHERE
        sphere.pose.orientation.w = 1.
        sphere.scale.x = sphere.scale.y = sphere.scale.z = .045
        sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = .2, .8, 1., .65
        visual = InteractiveMarkerControl()
        visual.name = 'goal_visual'
        visual.always_visible = True
        visual.markers.append(sphere)
        marker.controls.append(visual)
        s = math.sqrt(.5)
        for name, quat in [('x', (0.,0.,0.,1.)), ('y',(0.,0.,s,s)), ('z',(0.,-s,0.,s))]:
            control = InteractiveMarkerControl()
            control.name = 'move_' + name
            control.orientation.x, control.orientation.y, control.orientation.z, control.orientation.w = quat
            control.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
            control.orientation_mode = InteractiveMarkerControl.FIXED
            marker.controls.append(control)
        self.server.insert(marker, feedback_callback=self.feedback)
        self.server.applyChanges()
        self.dt = .02
        self.timer = self.create_timer(self.dt, self.update)
        self.diag_timer = self.create_timer(1., self.report)

    def feedback(self, msg):
        if msg.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            p = msg.pose.position
            target = np.array([p.x,p.y,p.z])
            if np.all(np.isfinite(target)):
                self.target = target
            self.server.applyChanges()

    def update(self):
        # Two small integration steps for numerical stability; publish at 50 Hz.
        for _ in range(2):
            self.q = self.ik.step(self.q, .01, neutral_goal(self.target), self.qnom)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.ik.kin.jointnames
        msg.position = self.q.tolist()
        self.pub.publish(msg)

    def report(self):
        track, grip, foot, tilt = errors(self.ik, self.q, self.target)
        self.get_logger().info(f'target error {track*1000:.1f} mm | grip error {grip*1000:.1f} mm | foot drift {foot*1000:.1f} mm | handle tilt {tilt:.1f} deg')


def main(args=None):
    rclpy.init(args=args)
    node = InteractiveNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
