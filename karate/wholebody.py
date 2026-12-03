'''wholebody.py

   Whole-body inverse kinematics for the G1 + sword: one big Jacobian with
   ALL robot joints (6 virtual floating-base + 12 legs + waist + 10 arms =
   29 columns), solved as a single weighted least-squares problem at every
   time step (differential IK, integrated at 100 Hz).

   Each task k contributes rows   sqrt(w_k) * J_k qdot = sqrt(w_k) * (xdot_k + LAM*e_k)
   Each joint j contributes a     sqrt(mu_j) * qdot_j  = sqrt(mu_j) * KP*(qnom_j - q_j)
   "motion cost" row (posture), so cheap joints (arms) move first and
   expensive ones (legs, pelvis tilt) only when the tasks require it.

   TASKS (weight)                                       rows
     feet planted: position + orientation    (5000)     12
     left hand on the handle: pos + axis     (5000)      6 (axis projected)
     balance: COM over the feet (deadband)   (3000)      2
     balance: COM toward mid-feet            (  10)      2
     chest faces the swing plane (torso yaw) (  20)      1
     blade cut point on its path / target    (100 strike, 20 otherwise)   3
     blade stays in the swing plane          (  50)      1
     blade swing angle (preferred)           (   5)      1
     blade edge leads the cut                (   2)      1
'''

import numpy as np

from karate.g1kin import Kinematics, Rotn, cross
from karate.swingplanner import (READY_SEED, READY_THETA, READY_HANDLE,
                                 armjoints, GRIP, LEFT_ON_HANDLE)


######################################################################
# Weights (see the docstring).  Tune here.
W_FEET   = 5000.0
W_GRIP   = 5000.0
W_COM    = 3000.0     # COM outside the support box (near-hard)
W_COM_C  = 10.0       # gentle pull of the COM to the middle of the feet
W_FACE   = 20.0       # chest faces the swing plane
CUT_EMAX = 0.05       # cap the cut point error used for feedback (m)
W_CUT    = {'strike': 100.0, 'other': 20.0}
W_PLANE  = 50.0
W_SWING  = 5.0
W_EDGE   = 2.0

LAM = 35.0          # task error feedback gain (1/s)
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
    'arm': 0.02,                                       # arms (cheapest)
}
LIMIT_ZONE = 0.10   # within 10% of a joint's range from a limit ...
LIMIT_GAIN = 400.0  # ... its motion cost rises steeply

# Geometry of the swing.
CUT_S      = 0.70   # cut point: 0.70 m up the blade from the handle origin
CROUCH     = 0.05   # ready stance lowers the pelvis 5 cm (knees bent)
THETA_UP   = -40.0  # raised blade angle (deg from vertical, + = forward)
THETA_HIT  = 55.0   # preferred blade angle at the hit
RAISE_DXZ  = np.array([-0.08, 0.32])    # handle offset, ready -> raised
# Balance: allowed COM box relative to the mid-feet point (x fwd, y left).
COM_X = (-0.01, 0.07)
COM_Y = (-0.03, 0.03)

ROBOT_BASE = ['base_x_joint', 'base_y_joint', 'base_z_joint',
              'base_yaw_joint', 'base_pitch_joint', 'base_roll_joint']
LEGS = [f'{s}_{j}_joint' for s in ('left', 'right')
        for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
TARGET_JOINTS = ['target_x_joint', 'target_y_joint', 'target_z_joint']
TARGET_HOME = np.array([0.84, 0.0, 1.31])     # target joints all zero
FEET = ['left_ankle_roll_link', 'right_ankle_roll_link']


def Roty(a):
    return Rotn([0, 1, 0], a)


def Rotz(a):
    return Rotn([0, 0, 1], a)


def eR(Rd, R):
    '''Orientation error (axis*angle, small-angle form).'''
    return 0.5 * (cross(R[:, 0], Rd[:, 0]) + cross(R[:, 1], Rd[:, 1]) +
                  cross(R[:, 2], Rd[:, 2]))


def blade_dir(theta_deg, psi):
    '''Blade direction: tilted theta forward in the swing plane facing psi.'''
    return Rotz(psi) @ Roty(np.radians(theta_deg)) @ np.array([0, 0, 1.0])


def group_of(name):
    if name.startswith('base_'):
        return name[:-6]
    for g in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'):
        if g in name:
            return g
    if name.startswith('waist'):
        return 'waist'
    return 'arm'


class WholeBodyIK:
    def __init__(self, urdf_xml):
        K = self.kin = Kinematics(urdf_xml)
        self.robotlinks = [l for l in K.mass if not l.startswith('target')]
        self.active = [i for i, n in enumerate(K.jointnames) if n not in TARGET_JOINTS]
        self.tidx = [K.index[n] for n in TARGET_JOINTS]
        self.mu0 = np.array([MU[group_of(K.jointnames[i])] for i in self.active])

        # Feet stay where they are in the standing (all-zero) pose.
        fk = K.fk_all(np.zeros(K.N))
        self.feet = {f: fk.T[f].copy() for f in FEET}
        mid = 0.5 * (fk.T[FEET[0]][:3, 3] + fk.T[FEET[1]][:3, 3])
        self.F = np.array([mid[0], mid[1], 0.0])         # mid-feet on the ground

    # ------------------------------------------------------------------
    def target_q(self, q, ptarget):
        q = q.copy()
        q[self.tidx] = np.asarray(ptarget) - TARGET_HOME
        return q

    def heading(self, ptarget):
        d = np.asarray(ptarget) - self.F
        return np.arctan2(d[1], d[0])

    # ------------------------------------------------------------------
    def step(self, q, dt, goal, qnom):
        '''One differential IK step.  goal = dict with
             cut, cutdot : desired cut point and velocity (world)
             a, adot     : desired blade direction and its derivative
             psi         : swing plane heading
             wcut        : weight of the cut point task
             pelvis_z    : optional desired pelvis height (ready computation)
        '''
        K, A = self.kin, self.active
        fk = K.fk_all(q)
        rows, rhs, wts = [], [], []

        def add(J, e, w, ff=None):
            J = np.atleast_2d(J)[:, A]
            e = np.atleast_1d(e)
            rows.append(np.sqrt(w) * J)
            rhs.append(np.sqrt(w) * ((0 if ff is None else np.atleast_1d(ff)) + LAM * e))

        # 1. Feet planted.
        for f in FEET:
            T = fk.T[f]
            Jv, Jw = fk.jac(f, T[:3, 3])
            add(Jv, self.feet[f][:3, 3] - T[:3, 3], W_FEET)
            add(Jw, eR(self.feet[f][:3, :3], T[:3, :3]), W_FEET)

        # 2. Left hand on the handle (relative to the sword).
        Th, TL = fk.T['sword_handle_link'], fk.T['left_wrist_roll_rubber_hand']
        ph = Th[:3, :3] @ np.array([0, 0, LEFT_ON_HANDLE]) + Th[:3, 3]
        pL = TL[:3, :3] @ GRIP['left'] + TL[:3, 3]
        Jvh, Jwh = fk.jac('sword_handle_link', ph)
        JvL, JwL = fk.jac('left_wrist_roll_rubber_hand', pL)
        add(Jvh - JvL, pL - ph, W_GRIP)          # rows: d/dt(ph - pL) = -LAM*(ph-pL)
        zL, zh = TL[:3, 2], Th[:3, 2]
        P = np.eye(3) - np.outer(zL, zL)
        add(P @ (JwL - Jwh), cross(zL, zh), W_GRIP)

        # 3. Balance: COM inside the box over the feet (deadband).
        c = fk.com(self.robotlinks)
        rel = c[:2] - self.F[:2]
        clamp = np.array([np.clip(rel[0], *COM_X), np.clip(rel[1], *COM_Y)])
        Jc = fk.comjac(self.robotlinks)[:2]
        add(Jc, clamp - rel, W_COM)
        mid = np.array([np.mean(COM_X), np.mean(COM_Y)])
        add(Jc, mid - rel, W_COM_C)

        # 4. Sword: cut point and blade direction.
        a = Th[:3, 2]
        pc = Th[:3, :3] @ np.array([0, 0, CUT_S]) + Th[:3, 3]
        Jvc, _ = fk.jac('sword_handle_link', pc)
        _, Jw = fk.jac('sword_handle_link', Th[:3, 3])
        if goal.get('cut') is not None:
            e = goal['cut'] - pc
            ne = np.linalg.norm(e)
            if ne > CUT_EMAX:               # out of reach: pull, but not harder
                e = e * CUT_EMAX / ne
            add(Jvc, e, goal['wcut'], goal.get('cutdot'))
        if goal.get('a') is not None:
            ad = goal['a']
            n = Rotz(goal['psi']) @ np.array([0, 1.0, 0])      # swing plane normal
            m = cross(n, ad)
            err = cross(a, ad)
            wd = cross(ad, goal.get('adot', np.zeros(3)))   # desired ang. vel.
            add(n @ Jw, n @ err, W_SWING, n @ wd)
            add(m @ Jw, m @ err, W_PLANE, m @ wd)
            yh = Th[:3, 1]
            ns = n if yh @ n >= 0 else -n
            add(ad @ Jw, ad @ cross(yh, ns), W_EDGE)

        # 5. Chest faces the swing plane (torso heading -> psi).
        if goal.get('psi') is not None:
            Tt = fk.T['torso_link']
            yaw = np.arctan2(Tt[1, 0], Tt[0, 0])
            e = (goal['psi'] - yaw + np.pi) % (2 * np.pi) - np.pi
            _, Jwt = fk.jac('torso_link', Tt[:3, 3])
            add(Jwt[2], e, W_FACE)

        # 6. Optional pelvis height (used to set up the ready crouch).
        if goal.get('pelvis_z') is not None:
            Tp = fk.T['pelvis']
            Jv, _ = fk.jac('pelvis', Tp[:3, 3])
            add(Jv[2], goal['pelvis_z'] - Tp[2, 3], 100.0)

        # 7. Posture / motion cost, rising near joint limits.
        qa, lo, hi = q[A], K.qmin[A], K.qmax[A]
        d = np.minimum(qa - lo, hi - qa) / (hi - lo)
        mu = self.mu0 * (1 + LIMIT_GAIN * np.clip(LIMIT_ZONE - d, 0, None)**2)
        rows.append(np.diag(np.sqrt(mu)))
        rhs.append(np.sqrt(mu) * KP * (qnom[A] - qa))

        Abig = np.vstack(rows)
        b = np.concatenate(rhs)

        # Solve, enforcing joint limits as an active set: any joint that
        # would cross a limit is stopped exactly at it, and the remaining
        # joints are re-solved to make up for it (instead of clipping
        # afterwards, which would silently break the hard tasks).
        lo_v = (lo + 1e-4 - qa) / dt            # allowed velocity range
        hi_v = (hi - 1e-4 - qa) / dt
        fixed = np.zeros(len(A), dtype=bool)
        qdot = np.zeros(len(A))
        for _ in range(6):
            free = ~fixed
            bb = b - Abig[:, fixed] @ qdot[fixed]
            qdot[free] = np.linalg.lstsq(Abig[:, free], bb, rcond=None)[0]
            over = free & ((qdot < lo_v) | (qdot > hi_v))
            if not over.any():
                break
            qdot[over] = np.clip(qdot[over], lo_v[over], hi_v[over])
            fixed |= over
        qdot = np.clip(qdot, lo_v, hi_v)

        qn = q.copy()
        qn[A] = qa + dt * qdot
        return qn

    # ------------------------------------------------------------------
    def ready_pose(self, ptarget):
        '''Ready stance: knees bent (pelvis CROUCH lower), two-hand grip,
           blade READY_THETA forward with the handle at READY_HANDLE (both
           relative to standing, lowered by the crouch).  Found by iterating
           the IK from a seed (no time pressure).'''
        K = self.kin
        q = np.zeros(K.N)
        for s in ('right', 'left'):
            q[[K.index[n] for n in armjoints(s)]] = READY_SEED[s]
            # Start with the knees slightly bent: straight legs are singular.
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

    def tool(self, q):
        '''Current handle pose, cut point, COM.'''
        fk = self.kin.fk_all(q)
        Th = fk.T['sword_handle_link']
        return Th, Th[:3, :3] @ np.array([0, 0, CUT_S]) + Th[:3, 3], fk.com(self.robotlinks)


######################################################################
#   Swing script: per target, turn/move -> hold -> raise -> strike ->
#   hold -> return.  Returns the goal for the IK at any time.
######################################################################
def quintic(t, T):
    s = min(max(t / T, 0.0), 1.0)
    return 10*s**3 - 15*s**4 + 6*s**5


class SwingScript:
    PHASES = [('move', 1.5), ('hold', 0.5), ('raise', 1.2), ('pause', 0.3),
              ('strike', 0.6), ('hit', 0.6), ('return', 1.0)]

    def __init__(self, ik, targets, ready_handle, ready_theta):
        self.ik = ik
        self.targets = [np.asarray(t, dtype=float) for t in targets]
        self.F = ik.F
        self.h_ready = ready_handle - self.F      # handle rel. to mid-feet (psi = 0)
        self.th_ready = ready_theta
        self.period = sum(T for _, T in self.PHASES)

    def phase(self, t):
        k, tc = divmod(t, self.period)
        k = int(k)
        for name, T in self.PHASES:
            if tc < T:
                return k, name, tc, T
            tc -= T
        return k, 'return', self.PHASES[-1][1], self.PHASES[-1][1]

    def _handle(self, which, psi, ptarget=None, theta=None):
        R = Rotz(psi)
        if which == 'ready':
            return self.F + R @ self.h_ready
        if which == 'raised':
            return self.F + R @ (self.h_ready + np.array([RAISE_DXZ[0], 0, RAISE_DXZ[1]]))
        # strike: put the cut point on the target
        return ptarget - CUT_S * blade_dir(theta, psi)

    def state(self, t):
        '''(target position, handle position, blade angle, heading, phase).'''
        k, name, tc, T = self.phase(t)
        tgt = self.targets[k % len(self.targets)]
        prev = self.targets[(k - 1) % len(self.targets)] if k > 0 else tgt
        psi = self.ik.heading(tgt)
        s = quintic(tc, T)
        if name == 'move':
            ptgt = prev + (tgt - prev) * s
            psi = self.ik.heading(prev) + (psi - self.ik.heading(prev)) * s
            return ptgt, self._handle('ready', psi), self.th_ready, psi, name
        if name == 'hold':
            return tgt, self._handle('ready', psi), self.th_ready, psi, name
        if name == 'raise':
            h = self._handle('ready', psi) + (self._handle('raised', psi) - self._handle('ready', psi)) * s
            return tgt, h, self.th_ready + (THETA_UP - self.th_ready) * s, psi, name
        if name == 'pause':
            return tgt, self._handle('raised', psi), THETA_UP, psi, name
        hs = self._handle('strike', psi, tgt, THETA_HIT)
        if name == 'strike':
            h = self._handle('raised', psi) + (hs - self._handle('raised', psi)) * s
            return tgt, h, THETA_UP + (THETA_HIT - THETA_UP) * s, psi, name
        if name == 'hit':
            return tgt, hs, THETA_HIT, psi, name
        # return
        h = hs + (self._handle('ready', psi) - hs) * s
        return tgt, h, THETA_HIT + (self.th_ready - THETA_HIT) * s, psi, name

    def goal(self, t, dt):
        tgt, h, th, psi, name = self.state(t)
        _, h2, th2, psi2, _ = self.state(t + dt)
        a, a2 = blade_dir(th, psi), blade_dir(th2, psi2)
        cut, cut2 = h + CUT_S * a, h2 + CUT_S * a2
        w = W_CUT['strike'] if name in ('strike', 'hit') else W_CUT['other']
        return tgt, name, {'cut': cut, 'cutdot': (cut2 - cut) / dt,
                           'a': a, 'adot': (a2 - a) / dt, 'psi': psi, 'wcut': w}
