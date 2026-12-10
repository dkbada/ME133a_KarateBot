'''wholebody.py

   Whole-body inverse kinematics for the G1 + sword: one big Jacobian with
   ALL robot joints (6 virtual floating-base + 12 legs + waist + arms: 29
   columns for the 23-DOF G1, 35 for the 29-DOF G1), solved at every time
   step (differential IK, integrated at 100 Hz).  See MODELS for what differs
   between the two.

   Two-level solve:
     PRIMARY   strict tasks, met exactly (feet, grip, keep-out plane)
     SECONDARY everything else, a weighted least-squares problem solved in
               the primary's null space, so it can never disturb the primary.
   Each secondary task k contributes rows  sqrt(w_k) * J_k qdot = sqrt(w_k) * (xdot_k + LAM*e_k)
   Each joint j contributes a              sqrt(mu_j) * qdot_j  = sqrt(mu_j) * KP*(qnom_j - q_j)
   "motion cost" row (posture), so cheap joints (arms) move first and
   expensive ones (legs, pelvis tilt) only when the tasks require it.

   STANCE: the feet stay planted side by side (parallel) throughout.

   HORIZONTAL CUT: after each vertical strike, the
   robot winds up with the blade to its right and sweeps it level through
   the dummy's neck to the left.  The blade stays tilted up by the model's
   hcut_elev while the cut point travels level.  The waist drives
   the sweep: a feedforward posture (arms in a pre-solved cut shape, waist
   turning) gives the desired path, and the tasks add any extra reach.

   PRIMARY TASKS (strict)                                rows
     feet planted: position + orientation               12
     left hand on the handle: pos + axis                 6 (axis projected)
     sword stays in front of the torso plane             1 per point that would cross it
              (pommel, blade root, both wrists)

   SECONDARY TASKS (weight)                              rows
     balance: COM inside support polygon     (3000)      1 per violated edge
              (convex hull of the feet, shrunk by COM_MARGIN; deadband)
     balance: COM toward polygon center      (  10)      2
     chest faces the swing plane (torso yaw) (  20)      1
     blade cut point on its path / target    (100 strike, 20 otherwise)   3
     blade stays in the swing plane          (  50)      1
     blade swing angle (preferred)           (   5)      1
     blade edge leads the cut                (   2)      1
     elbows below the shoulder-hand line     (  80)      1 per arm, only if too high
     elbows away from the torso              (  50)      1 per arm, only if too close
     straight wrists (29 DOF only)           (10 pitch, 3 yaw)  1 per joint, only if bent
'''

import numpy as np

from karate.g1kin import Kinematics, Rotn, cross            # FK, Jacobians, helpers
from scipy.optimize import least_squares    # used once, for the cut's arm shape



######################################################################
# Grip geometry and ready stance.

# Lists the five arm joints (shoulder x3, elbow, wrist roll) for the left or
# right arm.
def armjoints(side):
    return [f'{side}_shoulder_pitch_joint', f'{side}_shoulder_roll_joint',
            f'{side}_shoulder_yaw_joint',   f'{side}_elbow_joint',
            f'{side}_wrist_roll_joint']


# Grip geometry (meters), measured from the rubber hand meshes.
GRIP = {
    # Handle origin expressed in the right-hand frame (matches the URDF
    # joint 'right_hand_to_sword').
    'right': np.array([0.20,  0.005, -0.04]),
    # Left fist center in the left-hand frame (mirror of the right).
    'left':  np.array([0.20, -0.005,  0.00]),
}
# Where the left fist sits along the handle (handle frame z).
LEFT_ON_HANDLE = -0.065

# Ready stance: blade 30 deg forward, handle at (x,z) = (0.32, 0.95).
READY_THETA  = 30.0
READY_HANDLE = np.array([0.32, 0.95])

# Seed joint values (pitch, roll, yaw, elbow, wrist) for the ready stance:
# a natural two-handed grip, used as the starting guess for the arm solves.
READY_SEED = {
    'right': np.array([-1.31, -0.81,  1.51, 0.05,  1.93]),
    'left':  np.array([-0.74,  0.70, -1.22, 0.02, -1.41]),
}


######################################################################
# Secondary task weights (see the docstring).  Tune here.
# A task's rows are multiplied by sqrt(weight), so a weight 100x larger
# makes that task's error 100x more expensive in the least squares.
# (The primary tasks have no weights: they are met exactly.)
W_COM    = 3000.0     # COM outside the support box (near-hard)
W_COM_C  = 10.0       # gentle pull of the COM to the middle of the feet
W_FACE   = 20.0       # chest faces the swing plane
CUT_EMAX = 0.05       # cap the cut point error used for feedback (m)
W_CUT    = {'strike': 100.0, 'other': 20.0}   # cut point task, by phase
W_PLANE  = 50.0       # blade stays in the vertical swing plane
W_SWING  = 5.0        # preferred blade angle within the plane (soft)
W_EDGE   = 2.0        # blade edge (not the flat) leads the cut (soft); also
                      # keeps the body upright (without it the robot leans 40-70 deg)

#TASK 8: ELBOWS DOWN PREFERENCE
W_ELBOW_DOWN = 80.0  # Determines how strongly the solver prioritizes the elbow down correction   
ELBOW_MARGIN = 0.03  # Minimum desired distance below the shoulder-hand midpoint (When acheived, the W_Elbow Down var turns off) 

#TASK 9: ELBOWS OUT PREFERENCE
W_ELBOW_OUT = 50.0     # Priority of keeping elbows away from the torso
ELBOW_OUT_MARGIN = 0.16  # Minimum lateral distance from torso centerline (m)

#TASK 10: STRAIGHT WRIST PREF
W_WRIST_PITCH = 10.0
WRIST_PITCH_MARGIN = np.radians(15.0)

W_WRIST_YAW = 3.0
WRIST_YAW_MARGIN = np.radians(15.0)

LAM = 35.0          # task error feedback gain (1/s)

# Two-level solve: feet + grip + keep-out plane are the strict PRIMARY task;
# everything else is a weighted SECONDARY task solved in the primary's null space.
PRIMARY_RANK_TOL = 1e-4   # singular values below this x largest count as zero
PRIMARY_DAMP     = 0.05   # damping of the primary pseudo-inverse near singularities
# Joint speed limits: without them, an arm near a singular pose (e.g. almost
# straight) can be asked to spin at 50+ rad/s, and one 10 ms step then breaks
# the linearization (and the grip).  Enforced by scaling the whole motion.
VMAX_REVOLUTE  = 25.0     # rad/s (the URDF allows 37 for the arms)
# Damping of the SECONDARY solve: a small "prefer slower" term on every joint,
# so a near-singular direction cannot demand a huge velocity (which the speed
# cap would then turn into the whole robot freezing).
SECONDARY_DAMP = 0.05
VMAX_PRISMATIC = 1.5      # m/s (the virtual floating base)
KP  = 2.0           # posture pull toward the ready stance (1/s)

# Motion cost per joint group (bigger = more reluctant to move).
MU = {
    'base_x': 0.3, 'base_y': 0.3, 'base_z': 0.3,     # moving the pelvis
    'base_yaw': 2.0,                                   # turning the pelvis
    'base_pitch': 1.0,                                 # leaning
    'base_roll': 3.0,                                  # tipping sideways
    'hip_pitch': 0.5, 'knee': 0.5, 'ankle_pitch': 0.5, # sagittal legs
    'hip_roll': 1.0, 'hip_yaw': 2.0, 'ankle_roll': 2.0,# lateral legs
    'waist': 0.2,                                      # torso twist
    'waist_tilt': 0.6,                                 # torso bend (29 DOF only)
    'arm': 0.02,                                       # arms (cheapest)
    'wrist': 0.05,                                     # wrist pitch/yaw (29 DOF only)
}
# Realistic limits for the virtual pelvis tilt (the URDF allows +-86 deg):
# lean back at most 26 deg, sideways at most 14 deg.  Forward stays free:
# the balance task already limits it.
BASE_LIMITS = {'base_pitch_joint': (-0.45, 1.5), 'base_roll_joint': (-0.25, 0.25)}
LIMIT_ZONE = 0.10   # within 10% of a joint's range from a limit ...
LIMIT_GAIN = 400.0  # ... its motion cost rises steeply

# Geometry of the swing.
CUT_S      = 0.70   # cut point: 0.70 m up the blade from the handle origin
CROUCH     = 0.05   # ready stance lowers the pelvis 5 cm (knees bent)
THETA_UP   = -40.0  # raised blade angle (deg from vertical, + = forward)
THETA_HIT  = 55.0   # preferred blade angle at the hit
RAISE_DXZ  = np.array([-0.08, 0.32])    # handle offset, ready -> raised
# Horizontal cut: the contact point sweeps level
# through the dummy's neck, the sword turning about the body's vertical axis.
# On the 23-DOF G1 the blade cannot be held level: the wrists only roll, so
# the handle stays perpendicular to both forearms, and with the hands in front
# of the body the blade must point at least ~40 deg above horizontal (the
# 29-DOF wrists allow a flatter blade, see MODELS).  So the blade
# sweeps a shallow cone, tilted up HCUT_ELEV, while the cut travels level.
HCUT_S     = CUT_S  # contact point up the blade (same as the vertical strike)
HCUT_ELEV  = 40.0   # blade elevation above horizontal during the cut (deg, 23 DOF)
HCUT_DZ    = -0.11  # aim point: the neck, 0.11 m below the head center
HSWEEP     = 50.0   # sweep from 50 deg right of the target to 50 deg left (deg)
HFACE      = 1.0    # chest turns with the blade (fraction of the sweep angle):
                    # the waist and hips drive the cut, the arms hold their shape
HARM_MU    = 5.0    # during the horizontal cut, arms (and waist) are this much
                    # more reluctant to leave the feedforward posture
# During the horizontal cut the hips stay square and the pelvis level: these
# joint groups get this much more expensive, so the waist does the turning.
HMU_SCALE  = {'base_yaw': 10.0, 'hip_yaw': 10.0, 'base_roll': 10.0}
# Balance: the COM must stay inside the support polygon (convex hull of
# the foot contact points), shrunk by this margin.
COM_MARGIN = 0.04
# Foot sole contact points in the ankle-roll frame (from the URDF).
FOOT_CORNERS = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03],
                         [ 0.12, 0.030, -0.03], [ 0.12, -0.030, -0.03]])

STARTUP   = 3.0     # joint blend from the zero pose into the ready crouch (s)

# Keep-out plane (a strict PRIMARY task, like the feet and the grip).  The
# whole body (head, torso, pelvis, thighs) sits behind a plane KEEPOUT_DIST in
# front of the torso centerline, facing the way the chest faces.  If the parts of the
# sword that can reach the body (the pommel and the blade root) and the
# forearms' wrist ends stay in front of that plane, neither the sword nor the
# forearms can pass through the robot.  One inequality row
# per point, added to the primary only when the motion would otherwise take the
# point through the plane, so it never holds back a point moving away from it.
KEEPOUT_ON   = True   # False switches the keep-out plane off (ablate:=keepout)
KEEPOUT_DIST = 0.12   # plane distance in front of the torso centerline (m)
KEEPOUT_TILT = True   # True: the plane leans with the torso (its forward axis),
                      # so a forward lean cannot push the chest through it;
                      # False: the plane stays vertical
KEEPOUT_EMAX = 0.03   # cap on the error fed back: a point far behind the plane
                      # is pulled out over several steps, not in one jump
# (name, link, point in the link frame, radius kept in front of the plane)
# The wrist end of each forearm is included too: the forearms run from the
# elbows (held out to the sides) to the hands in front, and without these
# points they cut across the front corners of the chest.  (The wrist joint's
# position on the elbow link, the same in both models.)
KEEPOUT_POINTS = [('pommel',      'sword_handle_link', [0, 0, -0.12], 0.035),
                  ('blade root',  'sword_blade_link',  [0, 0,  0.00], 0.030),
                  ('left wrist',  'left_elbow_link',   [0.100,  0.0019, -0.010], 0.040),
                  ('right wrist', 'right_elbow_link',  [0.100, -0.0019, -0.010], 0.040)]

# Robot models.  Everything model-specific lives here; WholeBodyIK detects
# the model from the URDF (the 29-DOF one has wrist pitch/yaw joints).
#   hand      : hand links (the sword is fixed to the right one in the URDF)
#   grip      : handle origin in the right-hand frame / left fist center in
#               the left-hand frame (the left one is where the handle goes)
#   wrists    : wrist joints per arm (after shoulder pitch/roll/yaw, elbow)
#   theta_hit : preferred blade angle at the vertical hit (deg from vertical)
#   hcut_elev : blade elevation during the horizontal cut (deg above level)
#   hcut_dz   : horizontal cut aim point below the head center (m)
MODELS = {
    '23': {'urdf': 'g1_23dof_sword.urdf',
           'hand': {'right': 'right_wrist_roll_rubber_hand',
                    'left': 'left_wrist_roll_rubber_hand'},
           'grip': {'right': GRIP['right'], 'left': GRIP['left']},
           'wrists': ['wrist_roll'],
           'theta_hit': THETA_HIT, 'hcut_elev': HCUT_ELEV, 'hcut_dz': HCUT_DZ},
    # 29 DOF: wrist pitch and yaw (+-92 deg) and waist roll/pitch (+-30 deg).
    # With wrist pitch = yaw = 0 its arm is identical to the 23-DOF arm (the
    # grip point is 0.2005 m past the wrist roll joint in both), so the
    # 23-DOF ready seed carries over.
    '29': {'urdf': 'g1_29dof_sword.urdf',
           'hand': {'right': 'right_rubber_hand', 'left': 'left_rubber_hand'},
           'grip': {'right': np.array([0.075,  0.008, -0.04]),
                    'left':  np.array([0.075, -0.008,  0.00])},
           'wrists': ['wrist_roll', 'wrist_pitch', 'wrist_yaw'],
           # The wrists free the blade angle: the vertical strike can finish
           # flatter (60 deg from vertical, the flattest that keeps both hands
           # on the handle) and the horizontal cut can hold the blade at 20 deg
           # (flatter pushes the pommel into the chest).  From simulation sweeps.
           'theta_hit': 60.0, 'hcut_elev': 20.0, 'hcut_dz': HCUT_DZ},
}

# Ablation: the tasks that can be switched off (weight or flag set to 0),
# to show what each one is for.  Used by the 'ablate' node parameter.
ABLATIONS = {
    'swing':     ['W_SWING'],                      # preferred blade angle
    'plane':     ['W_PLANE'],                      # blade stays in the swing plane
    'edge':      ['W_EDGE'],                       # edge leads (keeps the body upright)
    'face':      ['W_FACE'],                       # chest faces the target
    'comc':      ['W_COM_C'],                      # COM pulled to the middle of the feet
    'elbowdown': ['W_ELBOW_DOWN'],                 # elbows below the shoulder-hand line
    'elbowout':  ['W_ELBOW_OUT'],                  # elbows away from the torso
    'wrist':     ['W_WRIST_PITCH', 'W_WRIST_YAW'], # straight wrists (29 DOF)
    'keepout':   ['KEEPOUT_ON'],                   # sword in front of the torso plane
}


# Turns off the tasks you name (e.g. 'edge', 'keepout') so you can see what
# happens without them.
def apply_ablation(names):
    '''Switch off the named tasks (see ABLATIONS) for this process.'''
    for name in names:
        if name not in ABLATIONS:
            raise ValueError(f"unknown task '{name}', use one of {tuple(ABLATIONS)}")
        for weight in ABLATIONS[name]:
            globals()[weight] = 0.0


# Joint name groups (as in the URDF).
ROBOT_BASE = ['base_x_joint', 'base_y_joint', 'base_z_joint',
              'base_yaw_joint', 'base_pitch_joint', 'base_roll_joint']
LEGS = [f'{s}_{j}_joint' for s in ('left', 'right')
        for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
TARGET_JOINTS = ['target_x_joint', 'target_y_joint', 'target_z_joint']   # not robot joints
TARGET_HOME = np.array([0.84, 0.0, 1.31])     # target joints all zero
FEET = ['left_ankle_roll_link', 'right_ankle_roll_link']   # the foot links


# Builds a rotation matrix that turns things by an angle around the y axis.
def Roty(a):
    '''Rotation by angle a (rad) about the y axis.'''
    return Rotn([0, 1, 0], a)


# Builds a rotation matrix that turns things by an angle around the z
# (vertical) axis.
def Rotz(a):
    '''Rotation by angle a (rad) about the z axis.'''
    return Rotn([0, 0, 1], a)


# Works out how far, and around which axis, one orientation has to turn to
# match another.
def eR(Rd, R):
    '''Orientation error (axis*angle, small-angle form).'''
    # Rotating R by this vector (as an angular velocity) turns it toward Rd.
    return 0.5 * (cross(R[:, 0], Rd[:, 0]) + cross(R[:, 1], Rd[:, 1]) +
                  cross(R[:, 2], Rd[:, 2]))


# Gives the direction the blade points, from its tilt angle and the direction
# the robot faces.
def blade_dir(theta_deg, psi):
    '''Blade direction: tilted theta forward in the swing plane facing psi.'''
    # Start pointing up (z), tilt forward about y by theta, then turn the
    # whole swing plane about the vertical by the heading psi.
    return Rotz(psi) @ Roty(np.radians(theta_deg)) @ np.array([0, 0, 1.0])


# Decides which motion-cost group a joint belongs to (arm, leg, waist...), to
# look up how reluctant it is to move.
def group_of(name):
    '''Motion-cost group (key into MU) of a joint name.'''
    if name.startswith('base_'):
        return name[:-6]                # 'base_pitch_joint' -> 'base_pitch'
    for g in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'):
        if g in name:
            return g                    # leg joints (left and right share a cost)
    if name in ('waist_roll_joint', 'waist_pitch_joint'):
        return 'waist_tilt'             # 29 DOF: torso bends over the hips
    if name.startswith('waist'):
        return 'waist'
    if 'wrist_pitch' in name or 'wrist_yaw' in name:
        return 'wrist'                  # 29 DOF: the extra wrist joints
    return 'arm'                        # everything else: shoulders, elbows, wrist roll


# The whole-body solver: knows the robot's joints and works out how every
# joint should move each step.
class WholeBodyIK:
    # Loads the robot model and sets up joint limits, motion costs and where
    # the feet start.
    def __init__(self, urdf_xml):
        K = self.kin = Kinematics(urdf_xml)
        # Which robot model this URDF is (see MODELS).
        self.model = '29' if 'right_wrist_pitch_joint' in K.index else '23'
        self.M = MODELS[self.model]
        self.hand = self.M['hand']
        self.grip = {k: np.asarray(v, dtype=float) for k, v in self.M['grip'].items()}
        # Links that belong to the robot (+ sword), for the center of mass.
        self.robotlinks = [l for l in K.mass if not l.startswith('target')]
        # Columns of the big Jacobian: every movable joint except the target's.
        self.active = [i for i, n in enumerate(K.jointnames) if n not in TARGET_JOINTS]
        self.tidx = [K.index[n] for n in TARGET_JOINTS]    # where the target sits in q
        # Base motion cost of each active joint (before the joint-limit boost).
        self.mu0 = np.array([MU[group_of(K.jointnames[i])] for i in self.active])
        self.groups = [group_of(K.jointnames[i]) for i in self.active]
        self.isarm = np.array([g in ('arm', 'wrist') for g in self.groups])
        self.iswaist = np.array([group_of(K.jointnames[i]) == 'waist' for i in self.active])
        # Joint limits used by the IK: the URDF's, with the pelvis tilt tightened.
        self.qmin, self.qmax = K.qmin.copy(), K.qmax.copy()
        for n, (lo, hi) in BASE_LIMITS.items():
            self.qmin[K.index[n]], self.qmax[K.index[n]] = lo, hi

        # Feet start where they are in the standing (all-zero) pose.
        fk = K.fk_all(np.zeros(K.N))
        self.set_feet({f: fk.T[f].copy() for f in FEET})

    # Lists the arm joints for one side, including the extra wrist joints on
    # the 29-DOF robot.
    def arms(self, side):
        '''Arm joint names for one side (shoulder, elbow, this model's wrists).'''
        return (armjoints(side)[:4] +
                [f'{side}_{w}_joint' for w in self.M['wrists']])

    # Records where the feet are planted and the point midway between them.
    def set_feet(self, feet):
        '''Planted foot poses, mid-feet point F (on the ground).'''
        self.feet = {f: T.copy() for f, T in feet.items()}
        mid = 0.5 * (self.feet[FEET[0]][:3, 3] + self.feet[FEET[1]][:3, 3])
        self.F = np.array([mid[0], mid[1], 0.0])    # reference point for headings

    # Works out the outline of the feet on the floor (the area the robot's
    # weight must stay over).
    @staticmethod
    def support_polygon(feet):
        '''Convex hull (counter-clockwise, 2D) of the given foot poses.'''
        # Every foot's four sole corners, in world xy.
        pts = np.vstack([(FOOT_CORNERS @ T[:3, :3].T + T[:3, 3])[:, :2]
                         for T in feet])
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]   # sort by x, then y
        # Keeps only the outer points of one half of the outline.
        def half(P):
            # Monotone-chain half hull: keep only left turns.
            h = []
            for p in P:
                while len(h) >= 2 and np.cross(h[-1] - h[-2], p - h[-2]) <= 0:
                    h.pop()             # drop points that would make a right turn
                h.append(p)
            return h
        lower, upper = half(pts), half(pts[::-1])
        return np.array(lower[:-1] + upper[:-1])        # join the two halves

    # ------------------------------------------------------------------
    # Moves the straw dummy's head to a given position.
    def target_q(self, q, ptarget):
        '''Copy of q with the target's slider joints set to put the head at ptarget.'''
        q = q.copy()
        q[self.tidx] = np.asarray(ptarget) - TARGET_HOME
        return q

    # Gives the angle the robot needs to turn to face a target.
    def heading(self, ptarget):
        '''Yaw angle (rad) from the mid-feet point to the target.'''
        d = np.asarray(ptarget) - self.F
        return np.arctan2(d[1], d[0])

    # ------------------------------------------------------------------
    # The main solver: one 10 ms step. Builds every task, solves primary then
    # secondary, returns the new joint angles.
    def step(self, q, dt, goal, qnom):
        '''One differential IK step.  goal = dict with
             cut, cutdot : desired cut point and velocity (world)
             a, adot     : desired blade direction and its derivative
             psi         : swing plane heading
             wcut        : weight of the cut point task
             pelvis_z    : optional desired pelvis height (ready computation)
             grip        : False to switch off the left-hand grip task
             qnomdot     : optional velocity of a moving posture target
             cut_s       : optional cut point distance up the blade (m)
             n           : optional swing plane normal (default: vertical
                           plane facing psi; the horizontal cut uses z)
             face        : optional chest heading (default: psi)
             arm_mu      : optional multiplier on the arms' and waist's motion cost
             qnom        : optional posture target (overrides the argument)
             mu_scale    : optional {joint group: multiplier} on motion costs
        '''
        # ============================================================
        # JACOBIAN: SETUP
        # ============================================================
        # Every task below adds rows to one of three lists:
        #   prows/prhs  PRIMARY equalities (feet, grip), met exactly
        #   krows/krhs  PRIMARY inequalities (keep-out plane), added only when needed
        #   rows/rhs    SECONDARY weighted rows (everything else)
        K, A = self.kin, self.active
        fk = K.fk_all(q)                        # all link poses for this q (once)
        rows, rhs = [], []                      # SECONDARY: weighted rows / right-hand sides
        prows, prhs = [], []                    # PRIMARY: strict rows (feet + grip)
        krows, krhs = [], []                    # PRIMARY inequalities (keep-out plane)

        # Puts one task's rows into the primary list (no weight) or the
        # secondary list (with a weight).
        def add(J, e, w=None, ff=None):
            # Add one task: its rows J (active columns only) and the desired
            # task velocity  feedforward + LAM * error.
            #   w=None : a strict PRIMARY task (no weight), solved exactly first.
            #   w      : a weighted SECONDARY task, rows scaled by sqrt(w).
            J = np.atleast_2d(J)[:, A]
            v = (0 if ff is None else np.atleast_1d(ff)) + LAM * np.atleast_1d(e)
            if w is None:
                prows.append(J)
                prhs.append(v * np.ones(J.shape[0]))
            else:
                rows.append(np.sqrt(w) * J)
                rhs.append(np.sqrt(w) * v)

        ##############################################################
        # 1. FEET PLANTED (PRIMARY)
        ##############################################################
        for f in FEET:
            Td = self.feet[f]                    # where this foot is planted
            T = fk.T[f]
            Jv, Jw = fk.jac(f, T[:3, 3])
            add(Jv, Td[:3, 3] - T[:3, 3])          # foot position (3 rows)
            add(Jw, eR(Td[:3, :3], T[:3, :3]))     # foot orientation (3 rows)

        ##############################################################
        # 2. LEFT HAND ON THE HANDLE (PRIMARY)
        ##############################################################
        # Relative to the sword, so the grip holds wherever the sword goes.
        Th, TL = fk.T['sword_handle_link'], fk.T[self.hand['left']]
        if goal.get('grip', True):
            ph = Th[:3, :3] @ np.array([0, 0, LEFT_ON_HANDLE]) + Th[:3, 3]  # spot on the handle
            pL = TL[:3, :3] @ self.grip['left'] + TL[:3, 3]                # left fist center
            Jvh, Jwh = fk.jac('sword_handle_link', ph)
            JvL, JwL = fk.jac(self.hand['left'], pL)
            # Relative position: the handle spot and the fist move together.
            add(Jvh - JvL, pL - ph)                 # d/dt(ph - pL) = -LAM*(ph-pL)
            # Relative axis: the fist's z axis lines up with the handle axis.
            # Projected with P so rotation about the fist's own axis is free.
            zL, zh = TL[:3, 2], Th[:3, 2]
            P = np.eye(3) - np.outer(zL, zL)
            add(P @ (JwL - Jwh), cross(zL, zh))

        ##############################################################
        # 3. BALANCE (SECONDARY)
        ##############################################################
        # COM inside the support polygon (deadband per edge), plus a gentle
        # pull toward its center.
        c = fk.com(self.robotlinks)[:2]          # COM, ground projection (x, y)
        Jc = fk.comjac(self.robotlinks)[:2]      # its 2xN Jacobian
        poly = self.support_polygon([self.feet[f] for f in FEET])   # outline of both feet
        for i in range(len(poly)):
            p0, p1 = poly[i], poly[(i + 1) % len(poly)]   # one edge
            t = (p1 - p0) / np.linalg.norm(p1 - p0)       # edge direction
            n = np.array([t[1], -t[0]])              # outward normal (ccw)
            # How far the COM is past the shrunk edge (positive = too far).
            viol = n @ (c - p0) + COM_MARGIN
            if viol > 0:
                add(n @ Jc, -viol, W_COM)        # push it back (only when violated)
        add(Jc, poly.mean(axis=0) - c, W_COM_C)   # gentle pull to the middle of the feet

        ##############################################################
        # 4. SWORD: CUT POINT AND BLADE DIRECTION (SECONDARY)
        ##############################################################
        a = Th[:3, 2]                            # current blade direction (handle z)
        cut_s = goal.get('cut_s', CUT_S)         # which point on the blade does the cutting
        pc = Th[:3, :3] @ np.array([0, 0, cut_s]) + Th[:3, 3]   # current cut point
        Jvc, _ = fk.jac('sword_handle_link', pc) # cut point Jacobian
        _, Jw = fk.jac('sword_handle_link', Th[:3, 3])          # sword angular Jacobian
        if goal.get('cut') is not None:
            e = goal['cut'] - pc                 # cut point error
            ne = np.linalg.norm(e)
            ff = goal.get('cutdot')              # path velocity (feedforward)
            if ne > CUT_EMAX:               # out of reach: pull, but not harder,
                e = e * CUT_EMAX / ne       # and fade out the path velocity
                if ff is not None:
                    ff = ff * max(0.0, 1.0 - (ne - CUT_EMAX) / CUT_EMAX)
            add(Jvc, e, goal['wcut'], ff=ff)
        if goal.get('a') is not None:
            ad = goal['a']                       # desired blade direction
            n = goal.get('n')                    # swing plane normal (given, or ...)
            if n is None:                        # ... the vertical plane facing psi
                n = Rotz(goal['psi']) @ np.array([0, 1.0, 0])
            m = cross(n, ad)                     # in-plane axis that tilts the blade out
            err = cross(a, ad)                   # rotation that turns a onto ad
            wd = cross(ad, goal.get('adot', np.zeros(3)))   # desired ang. vel.
            add(n @ Jw, n @ err, W_SWING, ff=n @ wd)   # swing angle within the plane (soft)
            add(m @ Jw, m @ err, W_PLANE, ff=m @ wd)   # stay in the plane (firm)
            yh = Th[:3, 1]                       # handle y = across the flat of the blade
            ns = n if yh @ n >= 0 else -n        # pick the nearer of +-normal
            add(ad @ Jw, ad @ cross(yh, ns), W_EDGE)   # roll so the edge leads (soft)

        ##############################################################
        # 5. CHEST FACES THE SWING PLANE (SECONDARY)
        ##############################################################
        # Torso heading -> psi.
        if goal.get('face', goal.get('psi')) is not None:
            Tt = fk.T['torso_link']
            yaw = np.arctan2(Tt[1, 0], Tt[0, 0])                  # torso heading
            face = goal.get('face', goal.get('psi'))             # desired chest heading
            e = (face - yaw + np.pi) % (2 * np.pi) - np.pi       # wrapped to +-pi
            _, Jwt = fk.jac('torso_link', Tt[:3, 3])
            add(Jwt[2], e, W_FACE)               # yaw rate row only

        ##############################################################
        # 6. PELVIS HEIGHT (SECONDARY, OPTIONAL)
        ##############################################################
        # Only used to set up the ready crouch.
        if goal.get('pelvis_z') is not None:
            Tp = fk.T['pelvis']
            Jv, _ = fk.jac('pelvis', Tp[:3, 3])
            add(Jv[2], goal['pelvis_z'] - Tp[2, 3], 100.0)

        ##############################################################
        # 7. POSTURE / MOTION COST (SECONDARY)
        ##############################################################
        # Rises steeply near joint limits.
        qa, lo, hi = q[A], self.qmin[A], self.qmax[A]
        d = np.minimum(qa - lo, hi - qa) / (hi - lo)     # distance to limit (fraction of range)
        mu = self.mu0 * (1 + LIMIT_GAIN * np.clip(LIMIT_ZONE - d, 0, None)**2)
        stiff = self.isarm | self.iswaist          # arms + waist (horizontal cut)
        mu = mu * np.where(stiff, goal.get('arm_mu', 1.0), 1.0)   # optional stiffening
        if goal.get('mu_scale'):                  # optional per-group cost changes
            mu = mu * np.array([goal['mu_scale'].get(g, 1.0) for g in self.groups])
        rows.append(np.diag(np.sqrt(mu)))        # one row per joint
        qnd = goal.get('qnomdot')                # optional moving posture target
        qnom = goal.get('qnom', qnom)             # optional phase-specific posture
        rhs.append(np.sqrt(mu) * ((0 if qnd is None else qnd[A]) + KP * (qnom[A] - qa)))

        ##############################################################
        # 8. ELBOW-DOWN POSTURE PREFERENCE (SECONDARY)
        ##############################################################
        for side in ('left', 'right'):

            # Identify relevant links.
            shoulder = K.joints_by_name(
                f'{side}_shoulder_pitch_joint')[3]
            elbow = f'{side}_elbow_link'
            hand = self.hand[side]

            # Current world positions.
            positionShoulder = fk.T[shoulder][:3, 3]
            positionElbow = fk.T[elbow][:3, 3]
            positionHand = fk.point(hand, self.grip[side])

            # Linear Jacobians.
            jacobianShoulder, _ = fk.jac(shoulder, positionShoulder)
            jacobianElbow, _ = fk.jac(elbow, positionElbow)
            jacobianHand, _ = fk.jac(hand, positionHand)

            # Maximum preferred elbow height.
            maxElbowHeight = 0.5 * (
                positionShoulder[2] + positionHand[2]
            ) - ELBOW_MARGIN

            # Positive when the elbow is too high.
            elbowHeightError = positionElbow[2] - maxElbowHeight

            # Jacobian of relative elbow height.
            jacobianElbowDown = jacobianElbow[2] - 0.5 * (
                jacobianShoulder[2] + jacobianHand[2]
            )

            # Correct only when the elbow is too high.
            if elbowHeightError > 0:
                add(jacobianElbowDown,
                    -elbowHeightError,
                    W_ELBOW_DOWN)

        ##############################################################
        # 9. ELBOW-OUT POSTURE PREFERENCE (SECONDARY)
        ##############################################################

        # Get the torso position and orientation.
        torso = 'torso_link'
        positionTorso = fk.T[torso][:3, 3]
        rotationTorso = fk.T[torso][:3, :3]

        for side in ('left', 'right'):

            # Identify the elbow link.
            elbow = f'{side}_elbow_link'
            positionElbow = fk.T[elbow][:3, 3]

            # Outward direction relative to the torso.
            sideSign = 1.0 if side == 'left' else -1.0
            outwardDirection = sideSign * rotationTorso[:, 1]

            # Current lateral distance from torso centerline.
            elbowDistance = outwardDirection @ (
                positionElbow - positionTorso
            )

            # Positive when the elbow is too close to the torso.
            elbowOutError = ELBOW_OUT_MARGIN - elbowDistance

            # Calculate relative elbow Jacobian.
            jacobianElbow, _ = fk.jac(elbow, positionElbow)
            jacobianTorso, _ = fk.jac(torso, positionElbow)

            jacobianElbowOut = outwardDirection @ (
                jacobianElbow - jacobianTorso
            )

            # Push outward only when the margin is violated.
            if elbowOutError > 0:
                add(jacobianElbowOut,
                    elbowOutError,
                    W_ELBOW_OUT)

        ##############################################################
        # 10. STRAIGHT-WRIST POSTURE PREFERENCE (SECONDARY, 29 DOF)
        ##############################################################

        if self.model == '29':
            for side in ('left', 'right'):
                for joint in ('wrist_pitch', 'wrist_yaw'):

                    # Select the corresponding weight and margin.
                    if joint == 'wrist_pitch':
                        wristWeight = W_WRIST_PITCH
                        wristMargin = WRIST_PITCH_MARGIN
                    else:
                        wristWeight = W_WRIST_YAW
                        wristMargin = WRIST_YAW_MARGIN

                    # Identify the wrist joint.
                    jointName = f'{side}_{joint}_joint'
                    jointIndex = K.index[jointName]

                    # Current wrist angle.
                    wristAngle = q[jointIndex]

                    # Nearest angle within the preferred range.
                    desiredWristAngle = np.clip(
                        wristAngle,
                        -wristMargin,
                        wristMargin
                    )

                    wristAngleError = desiredWristAngle - wristAngle

                    # Jacobian for the individual wrist joint.
                    jacobianWrist = np.zeros(K.N)
                    jacobianWrist[jointIndex] = 1.0

                    # Correct only when outside the preferred range.
                    if abs(wristAngleError) > 0:
                        add(jacobianWrist,
                            wristAngleError,
                            wristWeight)

        ##############################################################
        # 11. KEEP-OUT PLANE IN FRONT OF THE TORSO (PRIMARY)
        ##############################################################

        # The plane: KEEPOUT_DIST in front of the torso centerline, facing the
        # chest's forward direction (kept vertical if KEEPOUT_TILT is False).
        forwardDirection = fk.T['torso_link'][:3, 0].copy()
        if not KEEPOUT_TILT:
            forwardDirection[2] = 0.0           # keep the plane vertical
        forwardDirection /= np.linalg.norm(forwardDirection)

        for name, link, offset, radius in KEEPOUT_POINTS:

            # Where this point is.
            positionPoint = fk.point(link, np.array(offset, dtype=float))

            # Its distance in front of the torso centerline.
            pointDistance = forwardDirection @ (positionPoint - positionTorso)

            # Positive when the point (plus its radius) is behind the plane.
            keepoutError = KEEPOUT_DIST + radius - pointDistance

            # Strict inequality: the point's velocity away from the plane must be
            # at least LAM * error.  In front of the plane (error < 0) this only
            # limits how fast it may approach; behind it, it must come back out
            # (capped, so a deep crossing does not demand a huge velocity).
            if KEEPOUT_ON:
                jacobianPoint, _ = fk.jac(link, positionPoint)
                jacobianTorso, _ = fk.jac(torso, positionPoint)
                krows.append((forwardDirection @ (jacobianPoint - jacobianTorso))[A])
                krhs.append(LAM * min(keepoutError, KEEPOUT_EMAX))

        # ============================================================
        # JACOBIAN: ASSEMBLY
        # ============================================================
        rows.append(np.sqrt(SECONDARY_DAMP) * np.eye(len(A)))   # prefer slower
        rhs.append(np.zeros(len(A)))
        Abig = np.vstack(rows)                   # SECONDARY: the big weighted Jacobian
        b = np.concatenate(rhs)                  # and its right-hand side
        J1 = np.vstack(prows)                    # PRIMARY: feet (+ grip) Jacobian; keep-out rows join below
        v1 = np.concatenate(prhs)                # and the velocities they must have

        # ------------------------------------------------------------
        # SOLVE: OVERVIEW
        # ------------------------------------------------------------
        # Two-level solve (null-space projection):
        #   1. primary   qp = J1^+ v1  (minimum-norm, exact; damped SVD so it
        #                stays bounded near singular poses, e.g. straight legs)
        #   2. secondary qdot = qp + N y,  N = basis of the null space of J1,
        #                y = weighted least squares of all the other tasks.
        #      Anything in N cannot change the primary tasks, so the feet, the
        #      grip and the keep-out plane are never traded off against the others.
        # Joint position limits, as an active set in two stages:
        #   A. Solve the primary alone; pin only joints IT pushes past a limit.
        #   B. Starting from A's pins, add the secondary; pin any further joints
        #      it pushes past a limit and re-solve both levels.  B is used.
        # (A joint pinned in B can occasionally cost the primary a little.)
        lo_v = (lo + 1e-4 - qa) / dt            # allowed velocity range
        hi_v = (hi - 1e-4 - qa) / dt

        # ------------------------------------------------------------
        # SOLVE: LEVEL 1, PRIMARY
        # ------------------------------------------------------------
        # Finds the smallest joint motion that meets the strict tasks exactly,
        # plus the directions left free.
        def primary(fixed, qdot):
            # Minimum-norm primary solution over the free joints (pinned joints
            # move by their saturated amount), and the null-space basis.
            free = ~fixed
            v1f = v1 - J1[:, fixed] @ qdot[fixed]
            U, S, Vt = np.linalg.svd(J1[:, free], full_matrices=True)
            r = int(np.sum(S > PRIMARY_RANK_TOL * S[0]))     # numerical rank
            Sinv = S[:r] / (S[:r]**2 + PRIMARY_DAMP**2)      # damped inverse
            return Vt[:r].T @ (Sinv * (U[:, :r].T @ v1f)), Vt[r:].T

        # ------------------------------------------------------------
        # SOLVE: LEVEL 2, SECONDARY
        # ------------------------------------------------------------
        # Uses only the free directions to satisfy the other tasks as well as
        # their weights allow.
        def secondary(fixed, qdot, qp, N):
            # Weighted least squares of the secondary rows within span(N).
            free = ~fixed
            A2f = Abig[:, free]
            AN = A2f @ N
            bb = b - Abig[:, fixed] @ qdot[fixed] - A2f @ qp
            return N @ np.linalg.solve(AN.T @ AN, AN.T @ bb)

        # ------------------------------------------------------------
        # SOLVE: JOINT LIMITS (ACTIVE SET)
        # ------------------------------------------------------------
        # Solves, freezes any joint that would pass its limit, and solves
        # again until none do.
        def pin_loop(qdot, fixed, with_secondary):
            # Active set: solve, pin joints that would cross a limit, repeat.
            qdot, fixed = qdot.copy(), fixed.copy()
            for _ in range(len(A)):
                qp, N = primary(fixed, qdot)
                full = qdot.copy()
                full[~fixed] = qp + (secondary(fixed, qdot, qp, N) if with_secondary else 0)
                over = ~fixed & ((full < lo_v) | (full > hi_v))
                if not over.any():
                    return full, fixed
                qdot[over] = np.clip(full[over], lo_v[over], hi_v[over])   # stop at the limit
                fixed |= over
            return np.clip(full, lo_v, hi_v), fixed

        # ------------------------------------------------------------
        # SOLVE: RUN IT (ADDING KEEP-OUT ROWS AS NEEDED)
        # ------------------------------------------------------------
        zero, none = np.zeros(len(A)), np.zeros(len(A), dtype=bool)
        waiting = list(range(len(krows)))       # keep-out rows not (yet) needed
        while True:
            qA, fixA = pin_loop(zero, none, False)                       # A
            qdot, _ = pin_loop(qA * fixA, fixA, True)                    # B
            qdot = np.clip(qdot, lo_v, hi_v)    # final safety clip
            # Keep-out plane: any point that would cross it gets its row added
            # to the primary, and both levels are solved again.
            crossing = [i for i in waiting if krows[i] @ qdot < krhs[i] - 1e-6]
            if not crossing:
                break
            J1 = np.vstack([J1] + [krows[i] for i in crossing])
            v1 = np.r_[v1, [krhs[i] for i in crossing]]
            waiting = [i for i in waiting if i not in crossing]

        # ------------------------------------------------------------
        # SOLVE: SPEED LIMITS AND INTEGRATION
        # ------------------------------------------------------------
        # Speed limits: if any joint would move too fast, slow the WHOLE
        # motion down uniformly.  This keeps its direction, so the primary
        # (feet, grip, keep-out) stays consistent and only lags, instead of breaking
        # the way freezing individual joints would.
        vmax = np.where(K.isprism[A], VMAX_PRISMATIC, VMAX_REVOLUTE)
        over = np.max(np.abs(qdot) / vmax)
        if over > 1.0:
            qdot = qdot / over

        qn = q.copy()
        qn[A] = qa + dt * qdot                   # integrate one time step
        return qn

    # ------------------------------------------------------------------
    # Finds the ready stance (knees bent, sword held forward) by running the
    # solver until it settles.
    def ready_pose(self, ptarget):
        '''Ready stance: knees bent (pelvis CROUCH lower), two-hand grip,
           blade READY_THETA forward with the handle at READY_HANDLE (both
           relative to standing, lowered by the crouch).  Found by iterating
           the IK from a seed (no time pressure).'''
        K = self.kin
        q = np.zeros(K.N)
        for s in ('right', 'left'):
            # Known grip pose (any extra 29-DOF wrist joints start at zero).
            q[[K.index[n] for n in armjoints(s)]] = READY_SEED[s]
            # Start with the knees slightly bent: straight legs are singular.
            q[K.index[f'{s}_hip_pitch_joint']] = -0.15
            q[K.index[f'{s}_knee_joint']] = 0.30
            q[K.index[f'{s}_ankle_pitch_joint']] = -0.15
        q = self.target_q(q, ptarget)
        a = blade_dir(READY_THETA, 0.0)          # blade 30 deg forward
        h = np.array([READY_HANDLE[0], 0.0, READY_HANDLE[1] - CROUCH])   # handle position
        goal = {'pelvis_z': 0.793 - CROUCH, 'cut': h + CUT_S * a, 'wcut': 100.0,
                'a': a, 'psi': 0.0}
        qnom = q.copy()
        for _ in range(500):                     # iterate until it settles
            q = self.step(q, 0.01, goal, qnom)
        return q

    # Plans the 3 s startup motion from standing straight to the ready stance.
    def startup(self, ptarget, dt=0.01):
        '''Startup motion, as a list of joint vectors at dt: blend from the
           zero pose into the ready crouch, through the IK so the feet stay
           flat on the floor (the grip switches on once the left hand
           arrives).  Returns (trajectory, final ready configuration).'''
        K = self.kin
        q0 = self.target_q(np.zeros(K.N), ptarget)   # zero pose (standing straight)
        qready = self.ready_pose(ptarget)            # ready crouch
        n = int(round(STARTUP / dt))
        q, traj = q0.copy(), []
        for i in range(n + 30):                  # + 0.3 s to settle with the grip on
            t = (i + 1) * dt
            s = quintic(t, STARTUP)              # blend fraction 0 -> 1
            sd = (quintic(t + dt, STARTUP) - s) / dt   # its rate
            goal = {'grip': t > STARTUP, 'qnomdot': (qready - q0) * sd}
            q = self.step(q, dt, goal, q0 + (qready - q0) * s)   # posture follows the blend
            traj.append(q)
        return traj, q

    # Finds one fixed arm shape that holds the sword at a given spot and angle
    # with both hands; used for the horizontal cut.
    def arm_shape(self, qbase, h, a):
        '''Arm joints (both arms) holding the handle at h with the blade along
           a, both hands on the handle, torso as in qbase (waist free).  Solved
           once by bounded least squares from qbase's arms.'''
        K = self.kin
        idx = [K.index['waist_yaw_joint']] + [K.index[n] for n in
                                               self.arms('right') + self.arms('left')]
        lo, hi = self.qmin[idx], self.qmax[idx]
        x0 = qbase[idx]

        # Measures how far a guess at the arm angles is from what arm_shape
        # wants.
        def res(x):
            q = qbase.copy()
            q[idx] = x
            fk = K.fk_all(q)
            Th, TL = fk.T['sword_handle_link'], fk.T[self.hand['left']]
            ph = Th[:3, :3] @ np.array([0, 0, LEFT_ON_HANDLE]) + Th[:3, 3]
            pL = TL[:3, :3] @ self.grip['left'] + TL[:3, 3]
            return np.r_[10 * (ph - pL),                 # left hand on the handle
                         3 * (TL[:3, 2] - Th[:3, 2]),    # ... along it
                         3 * (a - Th[:3, 2]),            # blade direction
                         3 * (h - Th[:3, 3]),            # handle position
                         0.05 * (x - x0)]                # stay close to the start
        x = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi)).x
        q = qbase.copy()
        q[idx] = x
        return q

    # Returns where the handle is, where the cut point is, and where the
    # center of mass is.
    def tool(self, q, cut_s=CUT_S):
        '''Current handle pose, cut point (cut_s up the blade), COM.'''
        fk = self.kin.fk_all(q)
        Th = fk.T['sword_handle_link']
        return Th, Th[:3, :3] @ np.array([0, 0, cut_s]) + Th[:3, 3], fk.com(self.robotlinks)


######################################################################
#   Swing script: per target, move -> hold -> raise -> pause -> strike ->
#   hit -> return, then (horizontal) back to neutral -> reorient -> wind ->
#   cut -> hold -> return.  Returns the goal for the IK at any time.
######################################################################
# A smooth 0-to-1 curve over a time T that starts and stops gently (no jerk).
def quintic(t, T):
    '''Smooth 0 -> 1 over [0, T], with zero velocity/acceleration at both ends.'''
    s = min(max(t / T, 0.0), 1.0)
    return 10*s**3 - 15*s**4 + 6*s**5


# The choreography: says where the sword should be at every moment, for every
# target.
class SwingScript:
    # Phases of one swing and their durations (s).
    PHASES = [('move', 1.5), ('hold', 0.5), ('raise', 1.2), ('pause', 0.3),
              ('strike', 0.6), ('hit', 0.6), ('return', 1.0)]

    # Return to neutral between vertical and horizontal cuts.
    BETWEEN_PHASES = [
        ('return_to_neutral', 1.0),
        ('hold_neutral',      0.2),
        ('reorient',          0.8)
    ]
    # Extra phases for the horizontal cut (appended after the vertical swing):
    # wind up (blade level, pointing right), sweep through the torso to the
    # left, hold the follow-through, and return to ready.
    HPHASES = [('wind', 1.2), ('hpause', 0.3), ('hcut', 0.7), ('hhold', 0.4),
               ('hreturn', 1.2)]

    # Sets up the list of targets, the order of the phases, and the arm shape
    # for the horizontal cut.
    def __init__(self, ik, targets, ready_handle, ready_theta, horizontal=False,
                 qready=None):
        self.ik = ik
        self.targets = [np.asarray(t, dtype=float) for t in targets]
        self.F = ik.F
        self.h_ready = ready_handle - self.F      # handle rel. to mid-feet (psi = 0)
        self.th_ready = ready_theta
        self.horizontal = horizontal              # also do a horizontal cut per target
        self.theta_hit = ik.M['theta_hit']        # this model's swing angles
        self.hcut_elev = ik.M['hcut_elev']
        self.hcut_dz = ik.M['hcut_dz']
        self.phases = self.PHASES + (
            self.BETWEEN_PHASES + self.HPHASES if horizontal else []
        )
        self.period = sum(T for _, T in self.phases)   # one full target cycle (s)
        if horizontal:
            # Arm shape for the cut (blade tilted HCUT_ELEV, hands in front),
            # solved once for the first target straight ahead, torso upright.
            # During the cut the arms hold this shape; the body turns.
            K = ik.kin
            self.qready = qready
            self.armidx = [K.index[n] for n in ik.arms('right') + ik.arms('left')]
            self.waist = K.index['waist_yaw_joint']
            tgt = self.targets[0]
            el = np.radians(self.hcut_elev)
            a0 = np.array([np.cos(el), 0.0, np.sin(el)])
            h0 = np.array([tgt[0], 0.0, tgt[2] + self.hcut_dz]) - HCUT_S * a0
            self.qcut = ik.arm_shape(qready, h0, a0)
            self.offsets = {}                      # per swing: path shift onto the target

    # Tells you which target you're on and which phase of the swing you're in
    # at a given time.
    def phase(self, t):
        '''(swing number k, phase name, time into the phase, phase duration).'''
        k, tc = divmod(t, self.period)          # which swing, and time within it
        k = int(k)
        for name, T in self.phases:
            if tc < T:
                return k, name, tc, T
            tc -= T
        return k, self.phases[-1][0], self.phases[-1][1], self.phases[-1][1]

    # Gives the handle position for the ready pose, the raised pose, or the
    # strike.
    def _handle(self, which, psi, ptarget=None, theta=None):
        '''Handle position for the ready/raised pose, or for the strike.'''
        R = Rotz(psi)                           # turn the pose toward the target
        if which == 'ready':
            return self.F + R @ self.h_ready
        if which == 'raised':
            return self.F + R @ (self.h_ready + np.array([RAISE_DXZ[0], 0, RAISE_DXZ[1]]))
        # strike: put the cut point on the target
        return ptarget - CUT_S * blade_dir(theta, psi)

    # For the vertical swing and the transitions: where the target, handle and
    # blade should be right now.
    def state(self, t):
        '''(target position, handle position, blade angle, heading, phase).'''

        k, name, tc, T = self.phase(t)

        tgt = self.targets[k % len(self.targets)]
        prev = self.targets[(k - 1) % len(self.targets)] if k > 0 else tgt

        psi = self.ik.heading(tgt)
        s = quintic(tc, T)


        ##############################################################
        # 1. TRANSITION BETWEEN OBJECTS
        ##############################################################

        # Move the object while the robot stays neutral.
        if name == 'move':
            targetPosition = prev + (tgt - prev) * s
            robotHeading = 0.0
            return targetPosition, self._handle('ready', robotHeading), \
                self.th_ready, robotHeading, name

        # Stabilize before beginning the motion.
        if name == 'hold':
            return tgt, self._handle('ready', psi), \
                self.th_ready, psi, name


        ##############################################################
        # 2. VERTICAL MOTION
        ##############################################################

        # Move from ready to raised position.
        if name == 'raise':
            readyHandle = self._handle('ready', psi)
            raisedHandle = self._handle('raised', psi)

            handlePosition = readyHandle + (raisedHandle - readyHandle) * s
            bladeAngle = self.th_ready + (THETA_UP - self.th_ready) * s

            return tgt, handlePosition, bladeAngle, psi, name

        # Pause in the raised position.
        if name == 'pause':
            return tgt, self._handle('raised', psi), THETA_UP, psi, name

        # Calculate the final handle position.
        finalHandle = self._handle('strike', psi, tgt, self.theta_hit)

        if name == 'strike':
            raisedHandle = self._handle('raised', psi)

            handlePosition = raisedHandle + (finalHandle - raisedHandle) * s
            bladeAngle = THETA_UP + (self.theta_hit - THETA_UP) * s

            return tgt, handlePosition, bladeAngle, psi, name

        # Hold the final position.
        if name == 'hit':
            return tgt, finalHandle, self.theta_hit, psi, name

        # Return to ready position.
        if name == 'return':
            readyHandle = self._handle('ready', psi)

            handlePosition = finalHandle + (readyHandle - finalHandle) * s
            bladeAngle = self.theta_hit + (self.th_ready - self.theta_hit) * s

            return tgt, handlePosition, bladeAngle, psi, name


        ##############################################################
        #3. TRANSITION BETWEEN VERTICAL AND HORIZONTAL MOTIONS
        ##############################################################

        # Return to standard forward-facing ready position.
        if name == 'return_to_neutral':
            robotHeading = self.ik.heading(tgt) * (1 - s)
            return tgt, self._handle('ready', robotHeading), \
                self.th_ready, robotHeading, name

        # Hold the standard ready position.
        if name == 'hold_neutral':
            robotHeading = 0.0
            return tgt, self._handle('ready', robotHeading), \
                self.th_ready, robotHeading, name

        # Reorient toward the same object.
        if name == 'reorient':
            robotHeading = self.ik.heading(tgt) * s
            return tgt, self._handle('ready', robotHeading), \
                self.th_ready, robotHeading, name

        # Catch undefined phases instead of silently continuing.
        raise ValueError(f"Unknown motion phase: {name}")

    # ------------------------------------------------------------------
    # Horizontal cut.  The motion is a feedforward posture: the arms blend
    # into the cut's arm shape, and the waist turns from HSWEEP right of the
    # target to HSWEEP left, so a rigid upper body turning at the waist does
    # the cut.  The desired sword path is that posture's own forward
    # kinematics (so posture and tasks agree), shifted so the impact lands
    # on this target's neck.  For the first target the shift is ~0; for the
    # others it is the extra reach the body must add by leaning, crouching
    # or turning the hips.
    # Builds the full-body posture for the horizontal cut at a given moment
    # (arms in the cut shape, waist turning).
    def _hposture(self, t):
        '''Feedforward posture (full joint vector) at time t of a horizontal phase.'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        psi = self.ik.heading(tgt)                         # turn toward the target
        s = quintic(tc, T)
        d0, d1 = -np.radians(HSWEEP), np.radians(HSWEEP)   # right, left of the target
        wc = self.qcut[self.waist] - self.qready[self.waist]   # waist of the cut shape
        # Waist angle (relative to ready) and how far the arms are into the cut shape.
        waist, f = {'wind':    (psi + (wc + HFACE * d0) * s, s),
                    'hpause':  (psi + wc + HFACE * d0, 1.0),
                    'hcut':    (psi + wc + HFACE * (d0 + (d1 - d0) * s), 1.0),
                    'hhold':   (psi + wc + HFACE * d1, 1.0),
                    'hreturn': (psi + (wc + HFACE * d1) * (1 - s), 1 - s)}[name]
        q = self.qready.copy()
        A = self.armidx
        q[A] = self.qready[A] + (self.qcut[A] - self.qready[A]) * f
        q[self.waist] = self.qready[self.waist] + waist
        return q

    # Works out where that horizontal-cut posture puts the sword and which way
    # the chest faces.
    def _hrigid(self, t):
        '''(posture, blade dir, cut point, chest heading) of the feedforward posture.'''
        q = self._hposture(t)
        fk = self.ik.kin.fk_all(q)
        Th, Tt = fk.T['sword_handle_link'], fk.T['torso_link']
        a = Th[:3, 2]
        return q, a, Th[:3, 3] + HCUT_S * a, np.arctan2(Tt[1, 0], Tt[0, 0])

    # Works out how far to shift the horizontal cut so it lands on this
    # target's neck (computed once per target).
    def _hoffset(self, k):
        '''Shift that puts swing k's impact (middle of the cut) on its aim point.'''
        if k not in self.offsets:
            t0 = k * self.period                           # start of swing k ...
            for name, T in self.phases:
                if name == 'hcut':
                    break
                t0 += T
            t_imp = t0 + dict(self.phases)['hcut'] / 2     # ... middle of its cut
            tgt = self.targets[k % len(self.targets)]
            aim = tgt + np.array([0, 0, self.hcut_dz])
            self.offsets[k] = aim - self._hrigid(t_imp)[2]
        return self.offsets[k]

    # Builds what the solver should aim for during the horizontal cut.
    def _hgoal(self, t, dt):
        '''IK goal during the horizontal phases.'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        t2 = t + dt if self.phase(t + dt)[1] in dict(self.HPHASES) else t
        q, a, c, face = self._hrigid(t)
        q2, a2, c2, _ = self._hrigid(t2)
        s, s2 = quintic(tc, T), quintic(tc + (t2 - t), T)
        # Fade the target shift in while winding up, out while returning.
        f = {'wind': (s, s2), 'hreturn': (1 - s, 1 - s2)}.get(name, (1.0, 1.0))
        off = self._hoffset(k)
        cut, cut2 = c + f[0] * off, c2 + f[1] * off
        # Strict from the wound-up pause through the follow-through.
        w = W_CUT['strike'] if name in ('hpause', 'hcut', 'hhold') else W_CUT['other']
        return tgt, name, {
            'cut': cut, 'cutdot': (cut2 - cut) / dt, 'cut_s': HCUT_S,
            'a': a, 'adot': (a2 - a) / dt,
            'n': np.array([0, 0, 1.0]),                    # sweep axis: vertical
            'psi': self.ik.heading(tgt), 'face': face, 'wcut': w,
            # Stiffening ramps in while winding up and stays on through the
            # return; it ramps out over the next target's 'move' (see goal()),
            # so nothing switches abruptly.
            'arm_mu': 1 + (HARM_MU - 1) * (s if name == 'wind' else 1.0),
            'mu_scale': {g: 1 + (v - 1) * (s if name == 'wind' else 1.0)
                         for g, v in HMU_SCALE.items()},
            'qnom': q, 'qnomdot': (q2 - q) / dt}

    # Gives the point being aimed at right now: the head for the vertical cut,
    # the neck for the horizontal one.
    def aim(self, t):
        '''(aim point, cut point distance) of the current phase: the head for
           the vertical swing, the neck for the horizontal cut.'''
        k, name, _, _ = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        if name in dict(self.HPHASES):
            return tgt + np.array([0, 0, self.hcut_dz]), HCUT_S
        return tgt, CUT_S

    # Main entry each step: returns the target position, phase name and the
    # solver's goals for this moment.
    def goal(self, t, dt):
        '''Target position, phase name and the IK goal dict at time t.'''
        name = self.phase(t)[1]
        if name in dict(self.HPHASES):
            return self._hgoal(t, dt)
        tgt, h, th, psi, name = self.state(t)
        # A moment later (for velocities); if that is already the horizontal
        # cut, hold still for this one step.
        t2 = t + dt if self.phase(t + dt)[1] not in dict(self.HPHASES) else t
        _, h2, th2, psi2, _ = self.state(t2)
        a, a2 = blade_dir(th, psi), blade_dir(th2, psi2)
        cut, cut2 = h + CUT_S * a, h2 + CUT_S * a2       # cut point now and next
        w = W_CUT['strike'] if name in ('strike', 'hit') else W_CUT['other']
        g = {'cut': cut, 'cutdot': (cut2 - cut) / dt,
             'a': a, 'adot': (a2 - a) / dt, 'psi': psi, 'wcut': w}
        if self.horizontal and name == 'move' and self.phase(t)[0] > 0:
            # Right after a horizontal cut: let its stiffening fade out over
            # the move to the next target, so arms and body re-settle together.
            _, _, tc, T = self.phase(t)
            r = 1 - quintic(tc, T)
            g['arm_mu'] = 1 + (HARM_MU - 1) * r
            g['mu_scale'] = {gg: 1 + (v - 1) * r for gg, v in HMU_SCALE.items()}
        return tgt, name, g