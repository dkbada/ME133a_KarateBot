'''
Whole-body inverse kinematics for the G1 holding a sword.

One Jacobian covers every robot joint (6 virtual floating-base joints, legs,
waist and arms: 29 columns for the 23-DOF G1, 35 for the 29-DOF G1) and is
solved every time step (differential IK, integrated at 100 Hz).

The solve has two levels:
  primary    strict tasks, met exactly (feet, grip, keep-out plane)
  secondary  everything else, as weighted least squares in the primary's
             null space, so it can never disturb the primary.

Secondary task k adds the rows  sqrt(w_k) * J_k qdot = sqrt(w_k) * (xdot_k + LAM*e_k)
and every joint j adds a posture ("motion cost") row
                                sqrt(mu_j) * qdot_j  = sqrt(mu_j) * KP*(qnom_j - q_j)
so cheap joints (arms) move first and expensive ones (legs, pelvis tilt) only
when the tasks need them to.

Horizontal cut: after each vertical strike the robot winds up with the blade
to its right and sweeps it level through the dummy's neck to the left.  The
blade stays tilted up by the model's hcut_elev while the cut point travels
level.  The waist drives the sweep: a feedforward posture (arms in a
pre-solved cut shape, waist turning) gives the path, and the tasks add any
extra reach.

Primary tasks                                         rows
  feet planted (position + orientation)               12
  left hand on the handle (position + axis)           6 (axis projected)
  sword/forearms in front of the torso plane          1 per point about to cross it
                                                      (pommel, blade root, wrists)

Secondary tasks                        weight         rows
  COM inside the support polygon       3000           1 per violated edge
  COM toward the polygon center        10             2
  chest faces the swing plane          20             1
  cut point on its path                100 / 20       3 (strike / otherwise)
  blade stays in the swing plane       50             1
  preferred blade swing angle          5              1
  blade edge leads the cut             2              1
  elbows below shoulder-hand line      80             1 per arm, only if too high
  elbows away from the torso           50             1 per arm, only if too close
  straight wrists (29 DOF only)        10 / 3         1 per joint, only if bent
'''

import numpy as np
from scipy.optimize import least_squares

from karate.g1kin import Kinematics, Rotn, cross


# ---------------------------------------------------------------------------
# Grip and ready stance
# ---------------------------------------------------------------------------

def armjoints(side):
    '''The five 23-DOF arm joints: shoulder pitch/roll/yaw, elbow, wrist roll.'''
    return [f'{side}_shoulder_pitch_joint', f'{side}_shoulder_roll_joint',
            f'{side}_shoulder_yaw_joint',   f'{side}_elbow_joint',
            f'{side}_wrist_roll_joint']


# Grip points (m), measured from the rubber hand meshes.  'right' is the
# handle origin in the right-hand frame (matches the URDF joint
# right_hand_to_sword); 'left' is the left fist center, mirrored.
GRIP = {
    'right': np.array([0.20,  0.005, -0.04]),
    'left':  np.array([0.20, -0.005,  0.00]),
}
LEFT_ON_HANDLE = -0.065     # left fist position along the handle (handle z)

# Ready stance: blade 30 deg forward, handle at (x, z) = (0.32, 0.95).
READY_THETA  = 30.0
READY_HANDLE = np.array([0.32, 0.95])

# Arm seed (pitch, roll, yaw, elbow, wrist) for a natural two-handed grip.
READY_SEED = {
    'right': np.array([-1.31, -0.81,  1.51, 0.05,  1.93]),
    'left':  np.array([-0.74,  0.70, -1.22, 0.02, -1.41]),
}


# ---------------------------------------------------------------------------
# Secondary task weights
# ---------------------------------------------------------------------------
# Rows are scaled by sqrt(weight), so a weight 100x larger makes that task's
# error 100x more expensive.  Primary tasks have no weight.

W_COM    = 3000.0   # COM outside the support polygon (nearly hard)
W_COM_C  = 10.0     # gentle pull of the COM toward the middle of the feet
W_FACE   = 20.0     # chest faces the swing plane
W_CUT    = {'strike': 100.0, 'other': 20.0}
CUT_EMAX = 0.05     # cap on the cut point error used for feedback (m)
W_PLANE  = 50.0     # blade stays in the swing plane
W_SWING  = 5.0      # preferred blade angle within the plane
W_EDGE   = 2.0      # edge (not the flat) leads the cut; this also keeps the
                    # body upright, without it the robot leans 40-70 deg

W_ELBOW_DOWN = 80.0
ELBOW_MARGIN = 0.03         # elbow at least this far below the shoulder-hand midpoint

W_ELBOW_OUT      = 50.0
ELBOW_OUT_MARGIN = 0.16     # elbow at least this far out from the torso centerline

W_WRIST_PITCH      = 10.0
WRIST_PITCH_MARGIN = np.radians(15.0)
W_WRIST_YAW        = 3.0
WRIST_YAW_MARGIN   = np.radians(15.0)


# ---------------------------------------------------------------------------
# Solver settings
# ---------------------------------------------------------------------------

LAM = 35.0      # task error feedback gain (1/s)
KP  = 2.0       # posture pull toward the nominal pose (1/s)

PRIMARY_RANK_TOL = 1e-4     # singular values below this * the largest count as zero
PRIMARY_DAMP     = 0.05     # damping of the primary pseudo-inverse
SECONDARY_DAMP   = 0.05     # small "prefer slower" term on every joint, so a
                            # near-singular direction can't demand a huge speed

# Speed limits.  Near a singular pose (e.g. an almost straight arm) a joint
# can be asked for 50+ rad/s, and one 10 ms step then breaks the
# linearization and the grip.  Enforced by scaling the whole motion.
VMAX_REVOLUTE  = 25.0       # rad/s (the URDF allows 37 for the arms)
VMAX_PRISMATIC = 1.5        # m/s (virtual floating base)

# Motion cost per joint group (bigger = more reluctant to move).
MU = {
    'base_x': 0.3, 'base_y': 0.3, 'base_z': 0.3,         # pelvis translation
    'base_yaw': 2.0,
    'base_pitch': 1.0,                                    # leaning
    'base_roll': 3.0,                                     # tipping sideways
    'hip_pitch': 0.5, 'knee': 0.5, 'ankle_pitch': 0.5,    # sagittal legs
    'hip_roll': 1.0, 'hip_yaw': 2.0, 'ankle_roll': 2.0,   # lateral legs
    'waist': 0.2,                                         # torso twist
    'waist_tilt': 0.6,                                    # torso bend (29 DOF)
    'arm': 0.02,
    'wrist': 0.05,                                        # wrist pitch/yaw (29 DOF)
}

# The URDF lets the virtual pelvis tilt +-86 deg.  Limit leaning back to
# 26 deg and sideways to 14 deg; forward is left to the balance task.
BASE_LIMITS = {'base_pitch_joint': (-0.45, 1.5), 'base_roll_joint': (-0.25, 0.25)}
LIMIT_ZONE = 0.10   # within 10% of its range from a limit, a joint's
LIMIT_GAIN = 400.0  # motion cost rises steeply


# ---------------------------------------------------------------------------
# Swing geometry
# ---------------------------------------------------------------------------

CUT_S     = 0.70    # cut point distance up the blade from the handle origin (m)
CROUCH    = 0.05    # ready stance lowers the pelvis 5 cm
THETA_UP  = -40.0   # raised blade angle (deg from vertical, + = forward)
THETA_HIT = 55.0    # preferred blade angle at the hit
RAISE_DXZ = np.array([-0.08, 0.32])     # handle offset from ready to raised

# Horizontal cut.  On the 23-DOF G1 the blade can't be held level: the wrists
# only roll, so the handle stays perpendicular to both forearms, and with the
# hands in front of the body the blade points at least ~40 deg above
# horizontal.  So the blade sweeps a shallow cone tilted up HCUT_ELEV while
# the cut point travels level.  (The 29-DOF wrists allow a flatter blade,
# see MODELS.)
HCUT_S    = CUT_S
HCUT_ELEV = 40.0    # blade elevation during the cut (deg, 23 DOF)
HCUT_DZ   = -0.11   # aim at the neck, 0.11 m below the head center
HSWEEP    = 50.0    # sweep from 50 deg right of the target to 50 deg left
HFACE     = 1.0     # chest turns with the blade (fraction of the sweep)
HARM_MU   = 5.0     # arms and waist this much stiffer about the feedforward posture
# Keep the hips square and the pelvis level so the waist does the turning.
HMU_SCALE = {'base_yaw': 10.0, 'hip_yaw': 10.0, 'base_roll': 10.0}

STARTUP = 3.0       # blend time from the zero pose into the ready crouch (s)


# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------

# The COM must stay inside the convex hull of the feet, shrunk by COM_MARGIN.
COM_MARGIN = 0.04
# Sole contact points in the ankle-roll frame (from the URDF).
FOOT_CORNERS = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03],
                         [ 0.12, 0.030, -0.03], [ 0.12, -0.030, -0.03]])


# ---------------------------------------------------------------------------
# Keep-out plane (primary)
# ---------------------------------------------------------------------------
# The body (head, torso, pelvis, thighs) sits behind a plane KEEPOUT_DIST in
# front of the torso centerline.  If the parts of the sword that can reach
# the body (pommel, blade root) and the wrist ends of the forearms stay in
# front of it, neither the sword nor the forearms can pass through the robot.
# Each point is an inequality, added to the primary only when the motion
# would otherwise carry it through the plane.
#
# The wrist points matter because the forearms run from the elbows (held out
# to the sides) to the hands in front, and would otherwise cut across the
# front corners of the chest.

KEEPOUT_ON   = True     # False turns it off (ablate:=keepout)
KEEPOUT_DIST = 0.12     # plane distance in front of the torso centerline (m)
KEEPOUT_TILT = True     # plane leans with the torso; False keeps it vertical
KEEPOUT_EMAX = 0.03     # cap on the error fed back, so a point deep behind
                        # the plane comes out over several steps

# (name, link, point in the link frame, radius kept clear of the plane)
KEEPOUT_POINTS = [('pommel',      'sword_handle_link', [0, 0, -0.12], 0.035),
                  ('blade root',  'sword_blade_link',  [0, 0,  0.00], 0.030),
                  ('left wrist',  'left_elbow_link',   [0.100,  0.0019, -0.010], 0.040),
                  ('right wrist', 'right_elbow_link',  [0.100, -0.0019, -0.010], 0.040)]


# ---------------------------------------------------------------------------
# Robot models
# ---------------------------------------------------------------------------
# Everything model-specific.  WholeBodyIK picks the model from the URDF (the
# 29-DOF one has wrist pitch/yaw joints).
#   hand       hand links (the sword is fixed to the right one)
#   grip       handle origin in the right-hand frame, left fist center in
#              the left-hand frame
#   wrists     wrist joints per arm, after shoulder pitch/roll/yaw and elbow
#   theta_hit  preferred blade angle at the vertical hit (deg from vertical)
#   hcut_elev  blade elevation during the horizontal cut (deg above level)
#   hcut_dz    horizontal cut aim point below the head center (m)

MODELS = {
    '23': {'urdf': 'g1_23dof_sword.urdf',
           'hand': {'right': 'right_wrist_roll_rubber_hand',
                    'left': 'left_wrist_roll_rubber_hand'},
           'grip': {'right': GRIP['right'], 'left': GRIP['left']},
           'wrists': ['wrist_roll'],
           'theta_hit': THETA_HIT, 'hcut_elev': HCUT_ELEV, 'hcut_dz': HCUT_DZ},

    # Adds wrist pitch/yaw (+-92 deg) and waist roll/pitch (+-30 deg).  With
    # wrist pitch = yaw = 0 the arm matches the 23-DOF arm (the grip point is
    # 0.2005 m past the wrist roll joint in both), so the ready seed carries
    # over.  The extra wrist freedom lets the strike finish flatter (60 deg,
    # the flattest that keeps both hands on) and the horizontal cut hold the
    # blade at 20 deg (flatter pushes the pommel into the chest).  Both from
    # simulation sweeps.
    '29': {'urdf': 'g1_29dof_sword.urdf',
           'hand': {'right': 'right_rubber_hand', 'left': 'left_rubber_hand'},
           'grip': {'right': np.array([0.075,  0.008, -0.04]),
                    'left':  np.array([0.075, -0.008,  0.00])},
           'wrists': ['wrist_roll', 'wrist_pitch', 'wrist_yaw'],
           'theta_hit': 60.0, 'hcut_elev': 20.0, 'hcut_dz': HCUT_DZ},
}


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
# Tasks that can be switched off (weight or flag set to 0) to show what each
# one is for.  Used by the 'ablate' node parameter.

ABLATIONS = {
    'swing':     ['W_SWING'],
    'plane':     ['W_PLANE'],
    'edge':      ['W_EDGE'],
    'face':      ['W_FACE'],
    'comc':      ['W_COM_C'],
    'elbowdown': ['W_ELBOW_DOWN'],
    'elbowout':  ['W_ELBOW_OUT'],
    'wrist':     ['W_WRIST_PITCH', 'W_WRIST_YAW'],
    'keepout':   ['KEEPOUT_ON'],
}


def apply_ablation(names):
    '''Switch off the named tasks (see ABLATIONS) for this process.'''
    for name in names:
        if name not in ABLATIONS:
            raise ValueError(f"unknown task '{name}', use one of {tuple(ABLATIONS)}")
        for weight in ABLATIONS[name]:
            globals()[weight] = 0.0


# ---------------------------------------------------------------------------
# Joint names and small helpers
# ---------------------------------------------------------------------------

ROBOT_BASE = ['base_x_joint', 'base_y_joint', 'base_z_joint',
              'base_yaw_joint', 'base_pitch_joint', 'base_roll_joint']
LEGS = [f'{s}_{j}_joint' for s in ('left', 'right')
        for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
FEET = ['left_ankle_roll_link', 'right_ankle_roll_link']

# The dummy's head is moved by three slider joints (not robot joints);
# all zero puts it at TARGET_HOME.
TARGET_JOINTS = ['target_x_joint', 'target_y_joint', 'target_z_joint']
TARGET_HOME = np.array([0.84, 0.0, 1.31])


def Roty(a):
    return Rotn([0, 1, 0], a)


def Rotz(a):
    return Rotn([0, 0, 1], a)


def eR(Rd, R):
    '''Orientation error (axis * angle, small-angle form) that turns R toward Rd.'''
    return 0.5 * (cross(R[:, 0], Rd[:, 0]) + cross(R[:, 1], Rd[:, 1]) +
                  cross(R[:, 2], Rd[:, 2]))


def blade_dir(theta_deg, psi):
    '''Blade direction tilted theta forward from vertical, in the swing plane
       facing heading psi.'''
    return Rotz(psi) @ Roty(np.radians(theta_deg)) @ np.array([0, 0, 1.0])


def group_of(name):
    '''Motion-cost group (key into MU) of a joint.'''
    if name.startswith('base_'):
        return name[:-6]                    # 'base_pitch_joint' -> 'base_pitch'
    for g in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'):
        if g in name:
            return g
    if name in ('waist_roll_joint', 'waist_pitch_joint'):
        return 'waist_tilt'
    if name.startswith('waist'):
        return 'waist'
    if 'wrist_pitch' in name or 'wrist_yaw' in name:
        return 'wrist'
    return 'arm'                            # shoulders, elbows, wrist roll


def quintic(t, T):
    '''Smooth 0 -> 1 over [0, T], zero velocity and acceleration at both ends.'''
    s = min(max(t / T, 0.0), 1.0)
    return 10*s**3 - 15*s**4 + 6*s**5


# ---------------------------------------------------------------------------
# Whole-body IK
# ---------------------------------------------------------------------------

class WholeBodyIK:
    def __init__(self, urdf_xml):
        K = self.kin = Kinematics(urdf_xml)
        self.model = '29' if 'right_wrist_pitch_joint' in K.index else '23'
        self.M = MODELS[self.model]
        self.hand = self.M['hand']
        self.grip = {k: np.asarray(v, dtype=float) for k, v in self.M['grip'].items()}

        # Robot (+ sword) links, for the center of mass.
        self.robotlinks = [l for l in K.mass if not l.startswith('target')]

        # Jacobian columns: every movable joint except the target's.
        self.active = [i for i, n in enumerate(K.jointnames) if n not in TARGET_JOINTS]
        self.tidx = [K.index[n] for n in TARGET_JOINTS]

        self.groups = [group_of(K.jointnames[i]) for i in self.active]
        self.mu0 = np.array([MU[g] for g in self.groups])
        self.isarm = np.array([g in ('arm', 'wrist') for g in self.groups])
        self.iswaist = np.array([g == 'waist' for g in self.groups])

        # URDF limits, with the pelvis tilt tightened.
        self.qmin, self.qmax = K.qmin.copy(), K.qmax.copy()
        for n, (lo, hi) in BASE_LIMITS.items():
            self.qmin[K.index[n]], self.qmax[K.index[n]] = lo, hi

        # Plant the feet where they are in the all-zero standing pose.
        fk = K.fk_all(np.zeros(K.N))
        self.set_feet({f: fk.T[f].copy() for f in FEET})

    def arms(self, side):
        '''Arm joint names for one side, including this model's wrists.'''
        return armjoints(side)[:4] + [f'{side}_{w}_joint' for w in self.M['wrists']]

    def set_feet(self, feet):
        '''Plant the feet at the given poses; F is the mid-feet point on the ground.'''
        self.feet = {f: T.copy() for f, T in feet.items()}
        mid = 0.5 * (self.feet[FEET[0]][:3, 3] + self.feet[FEET[1]][:3, 3])
        self.F = np.array([mid[0], mid[1], 0.0])

    @staticmethod
    def support_polygon(feet):
        '''Convex hull (counter-clockwise, 2D) of the sole corners of the given feet.'''
        pts = np.vstack([(FOOT_CORNERS @ T[:3, :3].T + T[:3, 3])[:, :2] for T in feet])
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

        # Monotone chain: build each half keeping only left turns.
        def cross2(a, b):       # z of a x b (np.cross dropped 2D vectors in NumPy 2.x)
            return a[0] * b[1] - a[1] * b[0]

        def half(P):
            h = []
            for p in P:
                while len(h) >= 2 and cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                    h.pop()
                h.append(p)
            return h

        lower, upper = half(pts), half(pts[::-1])
        return np.array(lower[:-1] + upper[:-1])

    def target_q(self, q, ptarget):
        '''Copy of q with the dummy's head moved to ptarget.'''
        q = q.copy()
        q[self.tidx] = np.asarray(ptarget) - TARGET_HOME
        return q

    def heading(self, ptarget):
        '''Yaw (rad) from the mid-feet point to the target.'''
        d = np.asarray(ptarget) - self.F
        return np.arctan2(d[1], d[0])

    def step(self, q, dt, goal, qnom):
        '''One differential IK step; returns the new joint vector.

           goal keys:
             cut, cutdot  desired cut point and its velocity (world)
             a, adot      desired blade direction and its derivative
             psi          swing plane heading
             wcut         weight of the cut point task
             pelvis_z     desired pelvis height (only for the ready pose)
             grip         False switches off the left-hand grip
             qnomdot      velocity of a moving posture target
             cut_s        cut point distance up the blade (m)
             n            swing plane normal (default: vertical plane facing
                          psi; the horizontal cut uses z)
             face         chest heading (default: psi)
             arm_mu       multiplier on the arm and waist motion cost
             qnom         posture target (overrides the argument)
             mu_scale     {joint group: multiplier} on motion costs
           All but the first few are optional.
        '''
        K, A = self.kin, self.active
        fk = K.fk_all(q)

        # Each task adds rows to one of three lists:
        #   prows/prhs  primary equalities (feet, grip)
        #   krows/krhs  primary inequalities (keep-out), added only when needed
        #   rows/rhs    weighted secondary rows
        prows, prhs = [], []
        krows, krhs = [], []
        rows, rhs = [], []

        def add(J, e, w=None, ff=None):
            '''Add a task with rows J and desired velocity ff + LAM*e.
               w=None makes it primary; otherwise it is secondary with weight w.'''
            J = np.atleast_2d(J)[:, A]
            v = (0 if ff is None else np.atleast_1d(ff)) + LAM * np.atleast_1d(e)
            if w is None:
                prows.append(J)
                prhs.append(v * np.ones(J.shape[0]))
            else:
                rows.append(np.sqrt(w) * J)
                rhs.append(np.sqrt(w) * v)

        Tt = fk.T['torso_link']
        p_torso = Tt[:3, 3]

        # --- Feet planted (primary) ---
        for f in FEET:
            Td, T = self.feet[f], fk.T[f]
            Jv, Jw = fk.jac(f, T[:3, 3])
            add(Jv, Td[:3, 3] - T[:3, 3])
            add(Jw, eR(Td[:3, :3], T[:3, :3]))

        # --- Left hand on the handle (primary) ---
        # Expressed relative to the sword, so the grip holds wherever it goes.
        Th, TL = fk.T['sword_handle_link'], fk.T[self.hand['left']]
        if goal.get('grip', True):
            ph = Th[:3, :3] @ np.array([0, 0, LEFT_ON_HANDLE]) + Th[:3, 3]
            pL = TL[:3, :3] @ self.grip['left'] + TL[:3, 3]
            Jvh, Jwh = fk.jac('sword_handle_link', ph)
            JvL, JwL = fk.jac(self.hand['left'], pL)
            add(Jvh - JvL, pL - ph)
            # Line the fist's z axis up with the handle.  The projection leaves
            # rotation about the fist's own axis free.
            zL, zh = TL[:3, 2], Th[:3, 2]
            P = np.eye(3) - np.outer(zL, zL)
            add(P @ (JwL - Jwh), cross(zL, zh))

        # --- Balance ---
        # Push the COM back only across edges it has crossed (a deadband),
        # plus a gentle pull toward the middle of the feet.
        c = fk.com(self.robotlinks)[:2]
        Jc = fk.comjac(self.robotlinks)[:2]
        poly = self.support_polygon([self.feet[f] for f in FEET])
        for i in range(len(poly)):
            p0, p1 = poly[i], poly[(i + 1) % len(poly)]
            t = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.array([t[1], -t[0]])             # outward normal (ccw polygon)
            viol = n @ (c - p0) + COM_MARGIN
            if viol > 0:
                add(n @ Jc, -viol, W_COM)
        add(Jc, poly.mean(axis=0) - c, W_COM_C)

        # --- Sword: cut point and blade direction ---
        a = Th[:3, 2]
        cut_s = goal.get('cut_s', CUT_S)
        pc = Th[:3, :3] @ np.array([0, 0, cut_s]) + Th[:3, 3]
        Jvc, _ = fk.jac('sword_handle_link', pc)
        _, Jw = fk.jac('sword_handle_link', Th[:3, 3])

        if goal.get('cut') is not None:
            e = goal['cut'] - pc
            ne = np.linalg.norm(e)
            ff = goal.get('cutdot')
            # Out of reach: cap the pull and fade out the path velocity.
            if ne > CUT_EMAX:
                e = e * CUT_EMAX / ne
                if ff is not None:
                    ff = ff * max(0.0, 1.0 - (ne - CUT_EMAX) / CUT_EMAX)
            add(Jvc, e, goal['wcut'], ff=ff)

        if goal.get('a') is not None:
            ad = goal['a']
            n = goal.get('n')
            if n is None:
                n = Rotz(goal['psi']) @ np.array([0, 1.0, 0])
            m = cross(n, ad)                        # tilts the blade out of the plane
            err = cross(a, ad)
            wd = cross(ad, goal.get('adot', np.zeros(3)))
            add(n @ Jw, n @ err, W_SWING, ff=n @ wd)
            add(m @ Jw, m @ err, W_PLANE, ff=m @ wd)
            # Roll the blade so its edge leads: the handle y axis (across the
            # flat) should line up with the plane normal, either sign.
            yh = Th[:3, 1]
            ns = n if yh @ n >= 0 else -n
            add(ad @ Jw, ad @ cross(yh, ns), W_EDGE)

        # --- Chest faces the swing plane ---
        face = goal.get('face', goal.get('psi'))
        if face is not None:
            yaw = np.arctan2(Tt[1, 0], Tt[0, 0])
            e = (face - yaw + np.pi) % (2 * np.pi) - np.pi
            _, Jwt = fk.jac('torso_link', p_torso)
            add(Jwt[2], e, W_FACE)

        # --- Pelvis height (only while finding the ready pose) ---
        if goal.get('pelvis_z') is not None:
            Tp = fk.T['pelvis']
            Jv, _ = fk.jac('pelvis', Tp[:3, 3])
            add(Jv[2], goal['pelvis_z'] - Tp[2, 3], 100.0)

        # --- Posture / motion cost ---
        # The cost rises steeply as a joint nears a limit.
        qa, lo, hi = q[A], self.qmin[A], self.qmax[A]
        d = np.minimum(qa - lo, hi - qa) / (hi - lo)
        mu = self.mu0 * (1 + LIMIT_GAIN * np.clip(LIMIT_ZONE - d, 0, None)**2)
        mu = mu * np.where(self.isarm | self.iswaist, goal.get('arm_mu', 1.0), 1.0)
        if goal.get('mu_scale'):
            mu = mu * np.array([goal['mu_scale'].get(g, 1.0) for g in self.groups])
        qnd = goal.get('qnomdot')
        qnom = goal.get('qnom', qnom)
        rows.append(np.diag(np.sqrt(mu)))
        rhs.append(np.sqrt(mu) * ((0 if qnd is None else qnd[A]) + KP * (qnom[A] - qa)))

        # --- Elbows down ---
        # Keep each elbow at least ELBOW_MARGIN below the midpoint of its
        # shoulder and hand.
        for side in ('left', 'right'):
            shoulder = K.joints_by_name(f'{side}_shoulder_pitch_joint')[3]
            elbow, hand = f'{side}_elbow_link', self.hand[side]
            p_sh = fk.T[shoulder][:3, 3]
            p_el = fk.T[elbow][:3, 3]
            p_hd = fk.point(hand, self.grip[side])
            too_high = p_el[2] - (0.5 * (p_sh[2] + p_hd[2]) - ELBOW_MARGIN)
            if too_high > 0:
                J_sh, _ = fk.jac(shoulder, p_sh)
                J_el, _ = fk.jac(elbow, p_el)
                J_hd, _ = fk.jac(hand, p_hd)
                add(J_el[2] - 0.5 * (J_sh[2] + J_hd[2]), -too_high, W_ELBOW_DOWN)

        # --- Elbows out ---
        # Keep each elbow at least ELBOW_OUT_MARGIN out to the side of the
        # torso centerline.
        for side, sign in (('left', 1.0), ('right', -1.0)):
            elbow = f'{side}_elbow_link'
            p_el = fk.T[elbow][:3, 3]
            out = sign * Tt[:3, 1]
            too_close = ELBOW_OUT_MARGIN - out @ (p_el - p_torso)
            if too_close > 0:
                J_el, _ = fk.jac(elbow, p_el)
                J_t, _ = fk.jac('torso_link', p_el)
                add(out @ (J_el - J_t), too_close, W_ELBOW_OUT)

        # --- Straight wrists (29 DOF) ---
        # Pull wrist pitch/yaw back inside +-margin when they bend past it.
        if self.model == '29':
            limits = {'wrist_pitch': (W_WRIST_PITCH, WRIST_PITCH_MARGIN),
                      'wrist_yaw':   (W_WRIST_YAW, WRIST_YAW_MARGIN)}
            for side in ('left', 'right'):
                for joint, (w, margin) in limits.items():
                    j = K.index[f'{side}_{joint}_joint']
                    err = np.clip(q[j], -margin, margin) - q[j]
                    if err != 0:
                        Jj = np.zeros(K.N)
                        Jj[j] = 1.0
                        add(Jj, err, w)

        # --- Keep-out plane (primary inequality) ---
        # Each point's speed away from the plane must be at least LAM * error.
        # In front of the plane (error < 0) that only limits how fast it may
        # approach; behind it, the point has to come back out.
        if KEEPOUT_ON:
            fwd = Tt[:3, 0].copy()
            if not KEEPOUT_TILT:
                fwd[2] = 0.0
            fwd /= np.linalg.norm(fwd)
            for _, link, offset, radius in KEEPOUT_POINTS:
                p = fk.point(link, np.array(offset, dtype=float))
                err = KEEPOUT_DIST + radius - fwd @ (p - p_torso)
                J_p, _ = fk.jac(link, p)
                J_t, _ = fk.jac('torso_link', p)
                krows.append((fwd @ (J_p - J_t))[A])
                krhs.append(LAM * min(err, KEEPOUT_EMAX))

        # Assemble.
        rows.append(np.sqrt(SECONDARY_DAMP) * np.eye(len(A)))
        rhs.append(np.zeros(len(A)))
        A2, b2 = np.vstack(rows), np.concatenate(rhs)
        J1, v1 = np.vstack(prows), np.concatenate(prhs)

        # Solve in two levels:
        #   1. primary    qp = J1^+ v1, minimum norm, with a damped SVD so it
        #                 stays bounded near singular poses (e.g. straight legs)
        #   2. secondary  qdot = qp + N y, with N a basis of J1's null space and
        #                 y the weighted least squares of everything else.
        # Nothing in N can change the primary tasks, so the feet, grip and
        # keep-out plane are never traded off against the rest.
        #
        # Joint limits are handled as an active set, in two passes:
        #   a. solve the primary alone and pin the joints it pushes past a limit
        #   b. from those pins, add the secondary, pin any further joints it
        #      pushes past a limit, and re-solve.  This result is used.
        # (A joint pinned in b can occasionally cost the primary a little.)
        lo_v = (lo + 1e-4 - qa) / dt
        hi_v = (hi - 1e-4 - qa) / dt

        def primary(fixed, qdot):
            '''Minimum-norm primary solution over the free joints, and the
               null-space basis.  Pinned joints move by their saturated amount.'''
            free = ~fixed
            v1f = v1 - J1[:, fixed] @ qdot[fixed]
            U, S, Vt = np.linalg.svd(J1[:, free], full_matrices=True)
            r = int(np.sum(S > PRIMARY_RANK_TOL * S[0]))
            Sinv = S[:r] / (S[:r]**2 + PRIMARY_DAMP**2)
            return Vt[:r].T @ (Sinv * (U[:, :r].T @ v1f)), Vt[r:].T

        def secondary(fixed, qdot, qp, N):
            '''Weighted least squares of the secondary rows within span(N).'''
            free = ~fixed
            A2f = A2[:, free]
            AN = A2f @ N
            bb = b2 - A2[:, fixed] @ qdot[fixed] - A2f @ qp
            return N @ np.linalg.solve(AN.T @ AN, AN.T @ bb)

        def pin_loop(qdot, fixed, with_secondary):
            '''Solve, pin joints that would cross a limit, repeat until none do.'''
            qdot, fixed = qdot.copy(), fixed.copy()
            for _ in range(len(A)):
                qp, N = primary(fixed, qdot)
                full = qdot.copy()
                full[~fixed] = qp + (secondary(fixed, qdot, qp, N) if with_secondary else 0)
                over = ~fixed & ((full < lo_v) | (full > hi_v))
                if not over.any():
                    return full, fixed
                qdot[over] = np.clip(full[over], lo_v[over], hi_v[over])
                fixed |= over
            return np.clip(full, lo_v, hi_v), fixed

        # Any keep-out point the solution would carry through the plane gets
        # its row added to the primary, and everything is solved again.
        zero, none = np.zeros(len(A)), np.zeros(len(A), dtype=bool)
        waiting = list(range(len(krows)))
        while True:
            qA, fixA = pin_loop(zero, none, False)
            qdot, _ = pin_loop(qA * fixA, fixA, True)
            qdot = np.clip(qdot, lo_v, hi_v)
            crossing = [i for i in waiting if krows[i] @ qdot < krhs[i] - 1e-6]
            if not crossing:
                break
            J1 = np.vstack([J1] + [krows[i] for i in crossing])
            v1 = np.r_[v1, [krhs[i] for i in crossing]]
            waiting = [i for i in waiting if i not in crossing]

        # If any joint would exceed its speed limit, slow the whole motion
        # down uniformly.  That keeps its direction, so the primary tasks only
        # lag instead of breaking the way clipping single joints would.
        vmax = np.where(K.isprism[A], VMAX_PRISMATIC, VMAX_REVOLUTE)
        over = np.max(np.abs(qdot) / vmax)
        if over > 1.0:
            qdot = qdot / over

        qn = q.copy()
        qn[A] = qa + dt * qdot
        return qn

    def ready_pose(self, ptarget):
        '''Ready stance: knees bent (pelvis CROUCH lower), two-hand grip, blade
           READY_THETA forward with the handle at READY_HANDLE (lowered by the
           crouch).  Found by running the IK from a seed until it settles.'''
        K = self.kin
        q = np.zeros(K.N)
        for s in ('right', 'left'):
            # Any extra 29-DOF wrist joints start at zero.
            q[[K.index[n] for n in armjoints(s)]] = READY_SEED[s]
            # Bend the knees a little to start: straight legs are singular.
            q[K.index[f'{s}_hip_pitch_joint']] = -0.15
            q[K.index[f'{s}_knee_joint']] = 0.30
            q[K.index[f'{s}_ankle_pitch_joint']] = -0.15
        q = self.target_q(q, ptarget)

        a = blade_dir(READY_THETA, 0.0)
        h = np.array([READY_HANDLE[0], 0.0, READY_HANDLE[1] - CROUCH])
        goal = {'pelvis_z': 0.793 - CROUCH, 'cut': h + CUT_S * a, 'wcut': 100.0,
                'a': a, 'psi': 0.0}
        qnom = q.copy()
        for _ in range(500):
            q = self.step(q, 0.01, goal, qnom)
        return q

    def startup(self, ptarget, dt=0.01):
        '''Blend from the zero pose into the ready crouch through the IK, so the
           feet stay flat.  The grip switches on once the left hand arrives.
           Returns (trajectory, final ready configuration).'''
        K = self.kin
        q0 = self.target_q(np.zeros(K.N), ptarget)
        qready = self.ready_pose(ptarget)
        n = int(round(STARTUP / dt))
        q, traj = q0.copy(), []
        for i in range(n + 30):                 # extra 0.3 s to settle with the grip on
            t = (i + 1) * dt
            s = quintic(t, STARTUP)
            sd = (quintic(t + dt, STARTUP) - s) / dt
            goal = {'grip': t > STARTUP, 'qnomdot': (qready - q0) * sd}
            q = self.step(q, dt, goal, q0 + (qready - q0) * s)
            traj.append(q)
        return traj, q

    def arm_shape(self, qbase, h, a):
        '''Waist yaw and both arms holding the handle at h with the blade along
           a, both hands on the handle, rest of the body as in qbase.  Solved
           once by bounded least squares, starting from qbase.'''
        K = self.kin
        idx = [K.index['waist_yaw_joint']] + [K.index[n] for n in
                                               self.arms('right') + self.arms('left')]
        lo, hi = self.qmin[idx], self.qmax[idx]
        x0 = qbase[idx]

        def res(x):
            q = qbase.copy()
            q[idx] = x
            fk = K.fk_all(q)
            Th, TL = fk.T['sword_handle_link'], fk.T[self.hand['left']]
            ph = Th[:3, :3] @ np.array([0, 0, LEFT_ON_HANDLE]) + Th[:3, 3]
            pL = TL[:3, :3] @ self.grip['left'] + TL[:3, 3]
            return np.r_[10 * (ph - pL),                # left hand on the handle
                         3 * (TL[:3, 2] - Th[:3, 2]),   # ... and along it
                         3 * (a - Th[:3, 2]),           # blade direction
                         3 * (h - Th[:3, 3]),           # handle position
                         0.05 * (x - x0)]               # stay near the start

        x = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi)).x
        q = qbase.copy()
        q[idx] = x
        return q

    def tool(self, q, cut_s=CUT_S):
        '''Handle pose, cut point (cut_s up the blade) and COM at q.'''
        fk = self.kin.fk_all(q)
        Th = fk.T['sword_handle_link']
        return Th, Th[:3, :3] @ np.array([0, 0, cut_s]) + Th[:3, 3], fk.com(self.robotlinks)


# ---------------------------------------------------------------------------
# Swing script
# ---------------------------------------------------------------------------

class SwingScript:
    '''Where the sword should be at any time, for each target in turn.

       Per target: move -> hold -> raise -> pause -> strike -> hit -> return,
       then optionally back to neutral -> reorient -> the horizontal cut
       (wind -> pause -> cut -> hold -> return).
    '''

    PHASES = [('move', 1.5), ('hold', 0.5), ('raise', 1.2), ('pause', 0.3),
              ('strike', 0.6), ('hit', 0.6), ('return', 1.0)]

    # Between the vertical and horizontal cuts.
    BETWEEN_PHASES = [('return_to_neutral', 1.0), ('hold_neutral', 0.2), ('reorient', 0.8)]

    # Horizontal cut: wind up with the blade to the right, sweep through the
    # neck to the left, hold the follow-through, return to ready.
    HPHASES = [('wind', 1.2), ('hpause', 0.3), ('hcut', 0.7), ('hhold', 0.4),
               ('hreturn', 1.2)]

    def __init__(self, ik, targets, ready_handle, ready_theta, horizontal=False,
                 qready=None):
        self.ik = ik
        self.targets = [np.asarray(t, dtype=float) for t in targets]
        self.F = ik.F
        self.h_ready = ready_handle - self.F        # relative to mid-feet, at psi = 0
        self.th_ready = ready_theta
        self.horizontal = horizontal
        self.theta_hit = ik.M['theta_hit']
        self.hcut_elev = ik.M['hcut_elev']
        self.hcut_dz = ik.M['hcut_dz']
        self.phases = self.PHASES + (self.BETWEEN_PHASES + self.HPHASES if horizontal else [])
        self.period = sum(T for _, T in self.phases)

        if horizontal:
            # The arm shape for the cut is solved once, for the first target
            # straight ahead with the torso upright.  During the cut the arms
            # hold this shape and the body turns.
            K = ik.kin
            self.qready = qready
            self.armidx = [K.index[n] for n in ik.arms('right') + ik.arms('left')]
            self.waist = K.index['waist_yaw_joint']
            tgt = self.targets[0]
            el = np.radians(self.hcut_elev)
            a0 = np.array([np.cos(el), 0.0, np.sin(el)])
            h0 = np.array([tgt[0], 0.0, tgt[2] + self.hcut_dz]) - HCUT_S * a0
            self.qcut = ik.arm_shape(qready, h0, a0)
            self.offsets = {}                       # per swing: path shift onto the target

    def phase(self, t):
        '''(swing number, phase name, time into the phase, phase duration).'''
        k, tc = divmod(t, self.period)
        k = int(k)
        for name, T in self.phases:
            if tc < T:
                return k, name, tc, T
            tc -= T
        return k, self.phases[-1][0], self.phases[-1][1], self.phases[-1][1]

    def _handle(self, which, psi, ptarget=None, theta=None):
        '''Handle position for the 'ready' or 'raised' pose turned to psi, or
           for the 'strike' (cut point on ptarget at blade angle theta).'''
        R = Rotz(psi)
        if which == 'ready':
            return self.F + R @ self.h_ready
        if which == 'raised':
            return self.F + R @ (self.h_ready + np.array([RAISE_DXZ[0], 0, RAISE_DXZ[1]]))
        return ptarget - CUT_S * blade_dir(theta, psi)

    def state(self, t):
        '''(target, handle position, blade angle, heading, phase) for the
           vertical swing and the transitions around it.'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        prev = self.targets[(k - 1) % len(self.targets)] if k > 0 else tgt
        psi = self.ik.heading(tgt)
        s = quintic(tc, T)

        # The dummy moves to the next target while the robot faces forward.
        if name == 'move':
            return prev + (tgt - prev) * s, self._handle('ready', 0.0), self.th_ready, 0.0, name
        if name == 'hold':
            return tgt, self._handle('ready', psi), self.th_ready, psi, name

        # Vertical strike.
        ready = self._handle('ready', psi)
        raised = self._handle('raised', psi)
        final = self._handle('strike', psi, tgt, self.theta_hit)

        if name == 'raise':
            return tgt, ready + (raised - ready) * s, \
                self.th_ready + (THETA_UP - self.th_ready) * s, psi, name
        if name == 'pause':
            return tgt, raised, THETA_UP, psi, name
        if name == 'strike':
            return tgt, raised + (final - raised) * s, \
                THETA_UP + (self.theta_hit - THETA_UP) * s, psi, name
        if name == 'hit':
            return tgt, final, self.theta_hit, psi, name
        if name == 'return':
            return tgt, final + (ready - final) * s, \
                self.theta_hit + (self.th_ready - self.theta_hit) * s, psi, name

        # Turn back to face forward, then toward the same target again for
        # the horizontal cut.
        if name == 'return_to_neutral':
            heading = psi * (1 - s)
        elif name == 'hold_neutral':
            heading = 0.0
        elif name == 'reorient':
            heading = psi * s
        else:
            raise ValueError(f'unknown phase: {name}')
        return tgt, self._handle('ready', heading), self.th_ready, heading, name

    # Horizontal cut.  The motion is a feedforward posture: the arms blend into
    # the cut's arm shape and the waist turns from HSWEEP right of the target
    # to HSWEEP left, so a rigid upper body turning at the waist makes the cut.
    # The desired sword path is that posture's own forward kinematics (so the
    # posture and the tasks agree), shifted so the impact lands on this
    # target's neck.  For the first target the shift is ~0; for the others it
    # is the extra reach the body has to add by leaning, crouching or turning
    # the hips.

    def _hposture(self, t):
        '''Feedforward posture (full joint vector) at time t of a horizontal phase.'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        psi = self.ik.heading(tgt)
        s = quintic(tc, T)
        d0, d1 = -np.radians(HSWEEP), np.radians(HSWEEP)
        wc = self.qcut[self.waist] - self.qready[self.waist]
        # (waist angle relative to ready, fraction of the way into the arm shape)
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

    def _hrigid(self, t):
        '''(posture, blade direction, cut point, chest heading) of the
           feedforward posture at time t.'''
        q = self._hposture(t)
        fk = self.ik.kin.fk_all(q)
        Th, Tt = fk.T['sword_handle_link'], fk.T['torso_link']
        a = Th[:3, 2]
        return q, a, Th[:3, 3] + HCUT_S * a, np.arctan2(Tt[1, 0], Tt[0, 0])

    def _hoffset(self, k):
        '''Shift that puts swing k's impact (middle of the cut) on its aim
           point.  Computed once per swing.'''
        if k not in self.offsets:
            t0 = k * self.period
            for name, T in self.phases:
                if name == 'hcut':
                    break
                t0 += T
            t_imp = t0 + dict(self.phases)['hcut'] / 2
            tgt = self.targets[k % len(self.targets)]
            aim = tgt + np.array([0, 0, self.hcut_dz])
            self.offsets[k] = aim - self._hrigid(t_imp)[2]
        return self.offsets[k]

    def _hgoal(self, t, dt):
        '''IK goal during the horizontal phases.'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        t2 = t + dt if self.phase(t + dt)[1] in dict(self.HPHASES) else t
        q, a, c, face = self._hrigid(t)
        q2, a2, c2, _ = self._hrigid(t2)
        s, s2 = quintic(tc, T), quintic(tc + (t2 - t), T)

        # Fade the target shift in while winding up and out while returning.
        f = {'wind': (s, s2), 'hreturn': (1 - s, 1 - s2)}.get(name, (1.0, 1.0))
        off = self._hoffset(k)
        cut, cut2 = c + f[0] * off, c2 + f[1] * off

        w = W_CUT['strike'] if name in ('hpause', 'hcut', 'hhold') else W_CUT['other']
        # Stiffening ramps in during the wind-up and stays on through the
        # return; goal() ramps it out over the next 'move'.
        ramp = s if name == 'wind' else 1.0
        return tgt, name, {
            'cut': cut, 'cutdot': (cut2 - cut) / dt, 'cut_s': HCUT_S,
            'a': a, 'adot': (a2 - a) / dt,
            'n': np.array([0, 0, 1.0]),
            'psi': self.ik.heading(tgt), 'face': face, 'wcut': w,
            'arm_mu': 1 + (HARM_MU - 1) * ramp,
            'mu_scale': {g: 1 + (v - 1) * ramp for g, v in HMU_SCALE.items()},
            'qnom': q, 'qnomdot': (q2 - q) / dt}

    def aim(self, t):
        '''(aim point, cut point distance): the head for the vertical swing,
           the neck for the horizontal cut.'''
        k, name, _, _ = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        if name in dict(self.HPHASES):
            return tgt + np.array([0, 0, self.hcut_dz]), HCUT_S
        return tgt, CUT_S

    def goal(self, t, dt):
        '''(target position, phase name, IK goal) at time t.'''
        k, name, tc, T = self.phase(t)
        if name in dict(self.HPHASES):
            return self._hgoal(t, dt)

        tgt, h, th, psi, name = self.state(t)
        # Look one step ahead for velocities, unless that step is already in
        # the horizontal cut; then hold still for this step.
        t2 = t + dt if self.phase(t + dt)[1] not in dict(self.HPHASES) else t
        _, h2, th2, psi2, _ = self.state(t2)
        a, a2 = blade_dir(th, psi), blade_dir(th2, psi2)
        cut, cut2 = h + CUT_S * a, h2 + CUT_S * a2
        w = W_CUT['strike'] if name in ('strike', 'hit') else W_CUT['other']
        g = {'cut': cut, 'cutdot': (cut2 - cut) / dt,
             'a': a, 'adot': (a2 - a) / dt, 'psi': psi, 'wcut': w}

        if self.horizontal and name == 'move' and k > 0:
            # Fade out the previous horizontal cut's stiffening over the move,
            # so the arms and body settle together.
            r = 1 - quintic(tc, T)
            g['arm_mu'] = 1 + (HARM_MU - 1) * r
            g['mu_scale'] = {gg: 1 + (v - 1) * r for gg, v in HMU_SCALE.items()}
        return tgt, name, g
