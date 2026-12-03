'''body_swing.py

   Whole-body vertical sword swing at a moving target.

   Node:        /body_swing
   Publish:     /joint_states           sensor_msgs/JointState
                (robot joints, the 6 virtual floating-base joints, and the
                 target's 3 slider joints, so RVIZ shows the target moving)

   The target (straw dummy head) cycles through TARGETS.  For each one the
   robot turns to face it, raises the sword, strikes so the blade's cut
   point lands on the head, and returns to ready.  All joints (base, legs,
   waist, arms) are solved together every step by WholeBodyIK (one big
   weighted Jacobian, see wholebody.py), so the body leans, crouches and
   turns only when the arms alone cannot reach.
'''

import os
import time
import rclpy
import numpy as np

from ament_index_python.packages import get_package_share_directory as pkgdir
from rclpy.executors             import ExternalShutdownException
from rclpy.node                  import Node
from sensor_msgs.msg             import JointState

from karate.wholebody            import (WholeBodyIK, SwingScript, LEGS, quintic,
                                         CUT_S)


# Target head positions (x fwd, y left, z up) in meters, and what each shows.
TARGETS = [
    (0.84,  0.00, 1.31),    # 1 baseline: within arm reach
    (1.05,  0.00, 1.25),    # 2 far: lean forward, hips back for balance
    (0.80,  0.00, 1.00),    # 3 low: crouch
    (0.78,  0.35, 1.25),    # 4 left: turn the torso
    (1.00, -0.30, 1.10),    # 5 right, far and low: everything together
    (0.65,  0.00, 1.55),    # 6 close and high: lean back, straighten up
    (1.40,  0.00, 1.20),    # 7 out of reach: best effort, stay balanced
]
STARTUP = 3.0               # seconds to blend from the zero pose to ready


class BodySwingNode(Node):
    def __init__(self):
        super().__init__('body_swing')

        urdf = os.path.join(pkgdir('karate'), 'urdf', 'g1_23dof_sword.urdf')
        with open(urdf, 'r') as f:
            self.ik = WholeBodyIK(f.read())
        K = self.ik.kin

        self.get_logger().info('Solving the ready stance...')
        self.qready = self.ik.ready_pose(TARGETS[0])
        Th, _, _ = self.ik.tool(self.qready)
        theta = np.degrees(np.arctan2(Th[0, 2], Th[2, 2]))
        self.script = SwingScript(self.ik, TARGETS, Th[:3, 3], theta)
        self.get_logger().info(
            f'Ready. {len(TARGETS)} targets, {self.script.period:.1f} s per swing.')

        self.q0 = self.ik.target_q(np.zeros(K.N), TARGETS[0])
        self.q = self.q0.copy()
        self.reported = -1

        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.dt = 0.01
        self.t0 = None              # wall-clock start (set on the first tick)
        self.t = 0.0
        self.timer = self.create_timer(self.dt, self.update)

    def update(self):
        if not self.context.ok():
            return
        # Follow the wall clock (so timer jitter does not slow the motion),
        # integrating the IK over the actual elapsed time (capped).
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        tnew = now - self.t0
        dt = min(max(tnew - self.t, 1e-3), 0.03)
        self.t = tnew
        if self.t < STARTUP:
            # Joint-space blend from the zero pose into the ready stance.
            self.q = self.q0 + (self.qready - self.q0) * quintic(self.t, STARTUP)
        else:
            ts = self.t - STARTUP
            tgt, name, goal = self.script.goal(ts, dt)
            self.q = self.ik.target_q(self.q, tgt)
            self.q = self.ik.step(self.q, dt, goal, self.qready)
            k, phase, tc, T = self.script.phase(ts)
            if phase == 'hit' and tc >= T - 0.05 and k != self.reported:
                self.report(k, tgt)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.ik.kin.jointnames
        msg.position = self.q.tolist()
        if self.context.ok():                   # not shutting down mid-step
            self.pub.publish(msg)

    def report(self, k, tgt):
        self.reported = k
        K, q = self.ik.kin, self.q
        Th, pc, c = self.ik.tool(q)
        legs = [K.index[n] for n in LEGS]
        dleg = np.degrees(np.abs(q[legs] - self.qready[legs]).max())
        self.get_logger().info(
            f'target {k % len(TARGETS) + 1} at {tuple(np.round(tgt, 2))}: '
            f'miss {np.linalg.norm(pc - tgt)*100:.1f} cm | '
            f'lean {np.degrees(q[K.index["base_pitch_joint"]]):+.0f} deg, '
            f'waist {np.degrees(q[K.index["waist_yaw_joint"]]):+.0f} deg, '
            f'max leg change {dleg:.0f} deg')


def main(args=None):
    rclpy.init(args=args)
    node = BodySwingNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
