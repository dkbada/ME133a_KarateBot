'''
   Whole-body vertical sword swing at a moving target.
   
   /body_swing node publishing /joint_states and sensor_msgs/JointState

   Parameters:  model    '23' (default) or '29'
                ablate   secondary tasks to switch off to show what each is for:
                         swing, plane, edge, face, comc, elbowdown, elbowout,
                         wrist, keepout.  Default: none.
                targets  which targets to cycle through, comma-separated
                         numbers 1-12 (e.g. '1,3,5').  Default: all.

   The target cycles through TARGETS. All joints solved together 
   every step by WholeBody.
'''

import os                           
import time                         
import rclpy                        
import numpy as np

from ament_index_python.packages import get_package_share_directory as pkgdir
from rclpy.executors             import ExternalShutdownException
from rclpy.node                  import Node
from rcl_interfaces.msg          import ParameterDescriptor
from sensor_msgs.msg             import JointState

from karate.wholebody            import WholeBodyIK, SwingScript, LEGS, MODELS, apply_ablation

from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from karate.wholebody import CUT_S

# Target head positions (x fwd, y left, z up) in m
TARGETS = [
    (0.84,  0.00, 1.31),    # 1 baseline: within arm reach
    (1.05,  0.00, 1.25),    # 2 far: lean forward, hips back for balance
    (0.80,  0.00, 1.00),    # 3 low: crouch
    (0.78,  0.35, 1.25),    # 4 left: turn the torso
    (1.00, -0.30, 1.10),    # 5 right, far and low: everything together
    (0.00,  0.00, 1.25),    # 6 close and high: lean back, straighten up
    (0.65,  0.00, 1.55),    # 7 close and high: lean back, straighten up
    # Further out: needs a deep lean, partly out of reach.
    (1.20,  0.00, 1.20),    # 8 far ahead: deep lean
    (1.20,  0.30, 1.15),    # 9 far left: lean + turn
    (1.20, -0.30, 1.15),    # 10 far right: lean + turn
    (1.30,  0.00, 1.00),    # 11 far and low: lean + crouch
    (1.40,  0.00, 1.20),    # 12 very far: partial reach, stay balanced
    (1.55,  0.00, 1.20),    # 13 out of reach: best effort, stay balanced
]


class BodySwingNode(Node):
    def __init__(self):
        super().__init__('body_swing')          

        self.tfBroadcaster = StaticTransformBroadcaster(self)

        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = 'sword_handle_link'
        tf.child_frame_id = 'tracking_point'

        tf.transform.translation.z = float(CUT_S)
        tf.transform.rotation.w = 1.0

        self.tfBroadcaster.sendTransform(tf)

        # Robot model: '23' or '29' DOF 
        model = str(self.declare_parameter(
            'model', '23', ParameterDescriptor(dynamic_typing=True)).value)
        if model not in MODELS:
            self.get_logger().error(f"model '{model}' unknown, use one of {tuple(MODELS)}")
            raise SystemExit(1)

        # Ablation: switch off some secondary tasks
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

        # Which targets to cycle through 
        sel = str(self.declare_parameter(
            'targets', '', ParameterDescriptor(dynamic_typing=True)).value)
        self.ids = [int(x) for x in sel.replace(' ', '').split(',') if x] or \
            list(range(1, len(TARGETS) + 1))
        if not all(1 <= i <= len(TARGETS) for i in self.ids):
            self.get_logger().error(f'targets must be numbers 1-{len(TARGETS)}')
            raise SystemExit(1)
        self.targets = [TARGETS[i - 1] for i in self.ids]

        # Read the installed URDF and build the whole-body IK from it
        urdf = os.path.join(pkgdir('karate'), 'urdf', MODELS[model]['urdf'])
        with open(urdf, 'r') as f:
            self.ik = WholeBodyIK(f.read())
        K = self.ik.kin

        # Plan the startup motion now, then play it back
        self.get_logger().info(f"G1 {model} DOF: planning the startup...")
        self.startup, self.qready = self.ik.startup(self.targets[0])
        self.tstart = len(self.startup) * 0.01          
        # The swing script works relative to the ready pose's handle and blade angle
        Th, _, _ = self.ik.tool(self.qready)
        theta = np.degrees(np.arctan2(Th[0, 2], Th[2, 2]))  # blade angle from vertical
        # Add the horizontal cut after each vertical strike
        horizontal = True
        self.script = SwingScript(self.ik, self.targets, Th[:3, 3], theta,
                                  horizontal=horizontal, qready=self.qready)
        cuts = 'vertical + horizontal' if horizontal else 'vertical'
        self.get_logger().info(
            f'Ready. Targets {self.ids}, {cuts}, {self.script.period:.1f} s per target.')

        # Joint vector and cut data to be reported
        self.q = self.startup[0].copy()         
        self.reported = -1  # last swing whose hit was logged
        self.hreported = -1                     
        self.hclosest = np.inf                  

        # Publisher and 100 Hz timer to call update()
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.dt = 0.01
        self.t0 = None              # wall-clock start (set on the first tick)
        self.t = 0.0                # seconds since start
        self.timer = self.create_timer(self.dt, self.update)

    def update(self):
        if not self.context.ok():
            return                              
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        tnew = now - self.t0
        dt = min(max(tnew - self.t, 1e-3), 0.03)    # real step, kept in 1-30 ms
        self.t = tnew
        if self.t < self.tstart:
            # Play back planned startup
            self.q = self.startup[min(int(self.t / 0.01), len(self.startup) - 1)]
        else:
            ts = self.t - self.tstart                     
            tgt, name, goal = self.script.goal(ts, dt)  # what the sword should do now
            self.q = self.ik.target_q(self.q, tgt)  # move dummy
            self.q = self.ik.step(self.q, dt, goal, self.qready)    # one whole-body IK step
            k, phase, tc, T = self.script.phase(ts)
            if phase == 'hit' and tc >= T - 0.05 and k != self.reported:
                self.report(k, tgt) # log the result once per swing
            if phase == 'hcut':
                # Horizontal cut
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

        # Publish every joint for RVIZ
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.ik.kin.jointnames
        msg.position = self.q.tolist()
        if self.context.ok():                   
            self.pub.publish(msg)

    def report(self, k, tgt):
        '''Log how close the strike came and how much the body was used.'''
        self.reported = k
        K, q = self.ik.kin, self.q
        Th, pc, c = self.ik.tool(q) # handle pose, cut point, COM
        legs = [K.index[n] for n in LEGS]
        dleg = np.degrees(np.abs(q[legs] - self.qready[legs]).max())    # biggest leg change
        self.get_logger().info(
            f'target {self.ids[k % len(self.ids)]} at {tuple(np.round(tgt, 2))}: '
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
