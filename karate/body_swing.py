'''body_swing.py

   Whole-body vertical sword swing at a moving target.

   Node:        /body_swing
   Publish:     /joint_states           sensor_msgs/JointState
                (robot joints, the 6 virtual floating-base joints, and the
                 target's 3 slider joints, so RVIZ shows the target moving)

   Parameters:  model    '23' (default) or '29' (G1 with 3-joint wrists and
                         a waist that also bends)
                ablate   secondary tasks to switch off, comma-separated, to show
                         what each is for (see ABLATIONS in wholebody.py):
                         swing, plane, edge, face, comc, elbowdown, elbowout,
                         wrist, keepout.  Default: none.
                targets  which targets to cycle through, comma-separated
                         numbers 1-12 (e.g. '1,3,5').  Default: all.
   The feet stay planted side by side.  Each target gets a vertical strike
   and then a horizontal cut (right to left).

   The target (straw dummy head) cycles through TARGETS.  For each one the
   robot turns to face it, raises the sword, strikes so the blade's cut
   point lands on the head, and returns to ready.  All joints (base, legs,
   waist, arms) are solved together every step by WholeBodyIK (one big
   weighted Jacobian, see wholebody.py), so the body leans, crouches and
   turns only when the arms alone cannot reach.
'''

import os                           # build file paths
import time                         # wall clock (time.monotonic)
import rclpy                        # ROS 2 Python client library
import numpy as np

from ament_index_python.packages import get_package_share_directory as pkgdir   # find installed files
from rclpy.executors             import ExternalShutdownException
from rclpy.node                  import Node
from rcl_interfaces.msg          import ParameterDescriptor
from sensor_msgs.msg             import JointState

from karate.wholebody            import WholeBodyIK, SwingScript, LEGS, MODELS, apply_ablation

#TIP TF NODE VISUALIZATION IMPORTS ########################################################################################################################
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from karate.wholebody import CUT_S, CUT_MIN_DIST

# Target head positions (x fwd, y left, z up) in meters, and what each shows.
TARGETS = [
    (0.84,  0.00, 1.31),    # 1 baseline: within arm reach
    (1.05,  0.00, 1.25),    # 2 far: lean forward, hips back for balance
    (0.80,  0.00, 1.00),    # 3 low: crouch
    (0.78,  0.35, 1.25),    # 4 left: turn the torso
    (1.00, -0.30, 1.10),    # 5 right, far and low: everything together
    (0.65,  0.00, 1.55),    # 6 close and high: lean back, straighten up
    # Further out: needs a deep lean, partly out of reach.
    (1.20,  0.00, 1.20),    # 7 far ahead: deep lean
    (1.20,  0.30, 1.15),    # 8 far left: lean + turn
    (1.20, -0.30, 1.15),    # 9 far right: lean + turn
    (1.30,  0.00, 1.00),    # 10 far and low: lean + crouch
    (1.40,  0.00, 1.20),    # 11 very far: partial reach, stay balanced
    (1.55,  0.00, 1.20),    # 12 out of reach: best effort, stay balanced
]


class BodySwingNode(Node):
    def __init__(self):
        super().__init__('body_swing')          # ROS node name

        # Visualize the existing tracking point.
        self.tfBroadcaster = StaticTransformBroadcaster(self)

        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = 'sword_handle_link'
        tf.child_frame_id = 'tracking_point'

        tf.transform.translation.z = float(CUT_S)
        tf.transform.rotation.w = 1.0

        self.tfBroadcaster.sendTransform(tf)

        # Robot model: '23' or '29' DOF (ros2 launch ... model:=29).
        # (Dynamic typing: 'model:=29' arrives as an integer, '23' default is text.)
        model = str(self.declare_parameter(
            'model', '23', ParameterDescriptor(dynamic_typing=True)).value)
        if model not in MODELS:
            self.get_logger().error(f"model '{model}' unknown, use one of {tuple(MODELS)}")
            raise SystemExit(1)

        # Ablation: switch off some secondary tasks (ros2 launch ... ablate:=edge).
        ablate = str(self.declare_parameter(
            'ablate', '', ParameterDescriptor(dynamic_typing=True)).value)
        ablate = [a.strip() for a in ablate.split(',') if a.strip()]
        try:
            apply_ablation(ablate)
        except ValueError as err:
            self.get_logger().error(str(err))
            raise SystemExit(1)
        if ablate:
            self.get_logger().warn('=' * 60)
            self.get_logger().warn(f'ABLATION: switched off {", ".join(ablate)}')
            self.get_logger().warn('=' * 60)

        # Which targets to cycle through (numbers 1-12; default: all).
        sel = str(self.declare_parameter(
            'targets', '', ParameterDescriptor(dynamic_typing=True)).value)
        self.ids = [int(x) for x in sel.replace(' ', '').split(',') if x] or \
            list(range(1, len(TARGETS) + 1))
        if not all(1 <= i <= len(TARGETS) for i in self.ids):
            self.get_logger().error(f'targets must be numbers 1-{len(TARGETS)}')
            raise SystemExit(1)
        self.targets = [TARGETS[i - 1] for i in self.ids]

        # Read the installed URDF and build the whole-body IK from it.
        urdf = os.path.join(pkgdir('karate'), 'urdf', MODELS[model]['urdf'])
        with open(urdf, 'r') as f:
            self.ik = WholeBodyIK(f.read())
        K = self.ik.kin

        # Plan the startup motion now (takes a few seconds), then play it
        # back: zero pose -> ready crouch (feet side by side).
        self.get_logger().info(f"G1 {model} DOF: planning the startup...")
        self.startup, self.qready = self.ik.startup(self.targets[0])
        self.tstart = len(self.startup) * 0.01          # startup duration (s)
        # The swing script works relative to the ready pose's handle and blade angle.
        Th, _, _ = self.ik.tool(self.qready)
        theta = np.degrees(np.arctan2(Th[0, 2], Th[2, 2]))   # blade angle from vertical
        # Add the horizontal cut after each vertical strike (solves its arm
        # shape once, from the ready pose).
        horizontal = True
        self.script = SwingScript(self.ik, self.targets, Th[:3, 3], theta,
                                  horizontal=horizontal, qready=self.qready)
        cuts = 'vertical + horizontal' if horizontal else 'vertical'
        self.get_logger().info(
            f'Ready. Targets {self.ids}, {cuts}, {self.script.period:.1f} s per target.')

        self.q = self.startup[0].copy()         # current joint vector (all joints)
        self.reported = -1                      # last swing whose hit was logged
        self.hreported = -1                     # ... and whose horizontal cut was
        self.hclosest = np.inf                  # closest cut point to the neck so far

        # Publisher and a 100 Hz timer that calls update().
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.dt = 0.01
        self.t0 = None              # wall-clock start (set on the first tick)
        self.t = 0.0                # seconds since start
        self.timer = self.create_timer(self.dt, self.update)

    def update(self):
        '''Called at 100 Hz: advance the motion one step and publish it.'''
        if not self.context.ok():
            return                              # ROS is shutting down
        # Follow the wall clock (so timer jitter does not slow the motion),
        # integrating the IK over the actual elapsed time (capped).
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        tnew = now - self.t0
        dt = min(max(tnew - self.t, 1e-3), 0.03)    # real step, kept in 1-30 ms
        self.t = tnew
        if self.t < self.tstart:
            # Play back the planned startup (crouch, then step if staggered).
            self.q = self.startup[min(int(self.t / 0.01), len(self.startup) - 1)]
        else:
            ts = self.t - self.tstart                     # time into the swings
            tgt, name, goal = self.script.goal(ts, dt)    # what the sword should do now
            self.q = self.ik.target_q(self.q, tgt)        # move the dummy
            self.q = self.ik.step(self.q, dt, goal, self.qready)   # one whole-body IK step
            k, phase, tc, T = self.script.phase(ts)
            if self.script.too_close(k):
                # Target inside the too-close cylinder: no cut, just say so once.
                if phase == 'hit' and k != self.reported:
                    self.reported = self.hreported = k
                    d = np.hypot(*(np.asarray(tgt[:2]) - self.script.F[:2]))
                    self.get_logger().info(
                        f'target {self.ids[k % len(self.ids)]} at {tuple(np.round(tgt, 2))}: '
                        f'too close ({d:.2f} m < {CUT_MIN_DIST:.2f} m), cut skipped')
            elif phase == 'hit' and tc >= T - 0.05 and k != self.reported:
                self.report(k, tgt)                       # log the result once per swing
            if phase == 'hcut' and not self.script.too_close(k):
                # Horizontal cut: track how close the cut point gets to the neck.
                aim, cut_s = self.script.aim(ts)
                _, pc, _ = self.ik.tool(self.q, cut_s)
                self.hclosest = min(self.hclosest, np.linalg.norm(pc - aim))
            if phase == 'hhold' and k != self.hreported:
                self.hreported = k
                self.get_logger().info(
                    f'target {self.ids[k % len(self.ids)]} horizontal cut: closest '
                    f'{self.hclosest*100:.1f} cm from the neck | waist '
                    f'{np.degrees(self.q[self.ik.kin.index["waist_yaw_joint"]]):+.0f} deg')
                self.hclosest = np.inf

        # Publish every joint (robot, floating base, target) for RVIZ.
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.ik.kin.jointnames
        msg.position = self.q.tolist()
        if self.context.ok():                   # not shutting down mid-step
            self.pub.publish(msg)

    def report(self, k, tgt):
        '''Log how close the strike came and how much the body was used.'''
        self.reported = k
        K, q = self.ik.kin, self.q
        Th, pc, c = self.ik.tool(q)             # handle pose, cut point, COM
        legs = [K.index[n] for n in LEGS]
        dleg = np.degrees(np.abs(q[legs] - self.qready[legs]).max())   # biggest leg change
        self.get_logger().info(
            f'target {self.ids[k % len(self.ids)]} at {tuple(np.round(tgt, 2))}: '
            f'miss {np.linalg.norm(pc - tgt)*100:.1f} cm | '
            f'lean {np.degrees(q[K.index["base_pitch_joint"]]):+.0f} deg, '
            f'waist {np.degrees(q[K.index["waist_yaw_joint"]]):+.0f} deg, '
            f'max leg change {dleg:.0f} deg')


def main(args=None):
    rclpy.init(args=args)                   # start ROS
    node = BodySwingNode()                  # plan and start the timer
    try:
        rclpy.spin(node)                    # run until Ctrl-C / shutdown
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
