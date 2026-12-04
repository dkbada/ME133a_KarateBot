'''g1kin.py

   Kinematics for the G1 + sword URDF (read directly from the URDF XML).

   kin = Kinematics(urdf_xml)      Parse joints (fixed, revolute, prismatic),
                                   link masses/COMs, and the tree structure.
   kin.jointnames, kin.index       Movable joints (the q vector order).
   kin.qmin, kin.qmax              Joint limits.

   kin.fkin(q, link) -> (T, J)     4x4 pose of 'link' and its 6xN geometric
                                   Jacobian [Jv; Jw] (N = all movable joints).

   For whole-body work, compute everything once per step:
   fk = kin.fk_all(q)              All link poses + joint axes/positions.
   fk.T[link]                      4x4 pose of a link.
   fk.jac(link, p)                 (Jv, Jw) of world point p rigidly attached
                                   to 'link' (3xN each).
   fk.com(), fk.comjac()           Whole-robot center of mass and its 3xN
                                   Jacobian (optionally over a subset of links).

   Jacobian columns (axis n_j and position p_j of joint j in the world):
     revolute:   Jv = n_j x (p - p_j),   Jw = n_j
     prismatic:  Jv = n_j,               Jw = 0
'''

import math                         # scalar cos/sin (faster than numpy for one number)
import numpy as np                  # vectors and matrices
import xml.etree.ElementTree as ET  # parse the URDF (it is plain XML)


def Rrpy(r, p, y):
    '''Rotation matrix from URDF roll/pitch/yaw: R = Rz(yaw) Ry(pitch) Rx(roll).'''
    # Precompute the six sines/cosines once.
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])   # roll about x
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])   # pitch about y
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])   # yaw about z
    return Rz @ Ry @ Rx             # URDF convention: roll first, then pitch, then yaw


def Rotn(n, a):
    '''Rodrigues: rotation by angle a about unit axis n.'''
    # R = I + sin(a) [n]x + (1 - cos(a)) [n]x^2, written out element by
    # element (much faster than building the matrices with numpy).
    x, y, z = float(n[0]), float(n[1]), float(n[2])   # axis components
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c                                        # "versine" term
    return np.array([[c + x*x*C,   x*y*C - z*s, x*z*C + y*s],
                     [y*x*C + z*s, c + y*y*C,   y*z*C - x*s],
                     [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


def cross(a, b):
    '''Fast cross product of 3-vectors (or rows of Nx3 arrays).'''
    # np.cross is general but slow for tiny arrays; this is ~10x faster.
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 1 and b.ndim == 1:
        # Two single 3-vectors: the textbook formula.
        return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                         a[0]*b[1] - a[1]*b[0]])
    # Otherwise treat each row as a 3-vector (broadcasting a single vector
    # against many rows), and cross them row by row.
    a, b = np.broadcast_arrays(np.atleast_2d(a), np.atleast_2d(b))
    return np.stack([a[:, 1]*b[:, 2] - a[:, 2]*b[:, 1],
                     a[:, 2]*b[:, 0] - a[:, 0]*b[:, 2],
                     a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]], axis=1)


def _floats(text, default):
    '''Parse a URDF attribute like "0 0 0.793" into floats (or use the default).'''
    return [float(v) for v in (text if text is not None else default).split()]


class Kinematics:
    # Joint types that have a joint variable q (fixed joints do not).
    MOVABLE = ('revolute', 'continuous', 'prismatic')

    def __init__(self, urdf_xml):
        root = ET.fromstring(urdf_xml)      # the <robot> element

        # Links: mass and COM offset (in the link frame).
        self.links = [l.get('name') for l in root.findall('link')]   # every link name
        self.mass, self.comoff = {}, {}     # link -> mass (kg), link -> COM offset (m)
        for l in root.findall('link'):
            inr = l.find('inertial')        # only links with <inertial> have mass
            if inr is not None and inr.find('mass') is not None:
                o = inr.find('origin')      # COM location inside the link frame
                self.mass[l.get('name')] = float(inr.find('mass').get('value'))
                self.comoff[l.get('name')] = np.array(
                    _floats(o.get('xyz') if o is not None else None, '0 0 0'))

        # Joints.
        self.joints = []                # (name, type, parent, child, T, axis)
        self.jointnames, lower, upper = [], [], []   # movable joints and their limits
        for j in root.findall('joint'):
            o = j.find('origin')        # fixed offset from the parent link frame
            T = np.eye(4)               # build that offset as a 4x4 transform
            T[:3, :3] = Rrpy(*_floats(o.get('rpy') if o is not None else None, '0 0 0'))
            T[:3, 3] = _floats(o.get('xyz') if o is not None else None, '0 0 0')
            a = j.find('axis')          # rotation/translation axis (URDF default is x)
            axis = np.array(_floats(a.get('xyz') if a is not None else None, '1 0 0'))
            axis = axis / np.linalg.norm(axis)       # make sure it is a unit vector
            jtype = j.get('type')
            self.joints.append((j.get('name'), jtype, j.find('parent').get('link'),
                                j.find('child').get('link'), T, axis))
            if jtype in self.MOVABLE:
                # This joint gets an entry in the joint vector q.
                self.jointnames.append(j.get('name'))
                lim = j.find('limit')   # joint limits (default +-pi if missing)
                lower.append(float(lim.get('lower', -np.pi)) if lim is not None else -np.pi)
                upper.append(float(lim.get('upper',  np.pi)) if lim is not None else np.pi)
        self.index = {n: i for i, n in enumerate(self.jointnames)}   # name -> q index
        self.qmin, self.qmax = np.array(lower), np.array(upper)
        self.N = len(self.jointnames)   # number of movable joints (length of q)

        # Tree: parent joint of each link, processing order (parents first),
        # and which movable joints lie above each link.
        self.parentjoint = {j[3]: j for j in self.joints}   # child link -> its joint
        children = {}                                        # link -> joints below it
        for j in self.joints:
            children.setdefault(j[2], []).append(j)
        # Root link(s): links that are nobody's child (here: 'world').
        roots = [l for l in self.links if l not in self.parentjoint]
        self.order = []                 # joints, parents before children
        stack = list(roots)
        while stack:                    # depth-first walk down the tree
            link = stack.pop()
            for j in children.get(link, []):
                self.order.append(j)    # a joint is visited after its parent link
                stack.append(j[3])      # then continue from its child link
        # ancestors[link][i] is True if movable joint i moves that link.  It is
        # the sparsity pattern of every Jacobian of a point on that link.
        self.ancestors = {l: np.zeros(self.N, dtype=bool) for l in roots}
        for j in self.order:
            m = self.ancestors[j[2]].copy()   # inherit the parent link's joints
            if j[1] in self.MOVABLE:
                m[self.index[j[0]]] = True    # ... plus this joint, if it moves
            self.ancestors[j[3]] = m
        # True for prismatic joints (they translate instead of rotate).
        self.isprism = np.array([self.joints_by_name(n)[1] == 'prismatic'
                                 for n in self.jointnames])

    def joints_by_name(self, name):
        '''The joint tuple (name, type, parent, child, T, axis) for a name.'''
        return next(j for j in self.joints if j[0] == name)

    def fk_all(self, q):
        '''Forward kinematics of every link for joint vector q (see FK).'''
        return FK(self, q)

    # Compatibility: pose + 6xN Jacobian of a link origin.
    def fkin(self, q, link):
        fk = FK(self, q)                       # all link poses
        T = fk.T[link]                         # this link's 4x4 pose
        Jv, Jw = fk.jac(link, T[:3, 3])        # Jacobian of its origin
        return T, np.vstack([Jv, Jw])          # stacked 6xN [Jv; Jw]


class FK:
    '''Forward kinematics of every link for one joint vector q.'''
    def __init__(self, kin, q):
        self.kin = kin
        self.T = {}                             # link name -> 4x4 world pose
        self.n = np.zeros((kin.N, 3))           # joint axes (world)
        self.p = np.zeros((kin.N, 3))           # joint positions (world)
        for l in kin.links:
            if l not in kin.parentjoint:
                self.T[l] = np.eye(4)           # root links sit at the world origin
        # Walk the joints parents-first, so the parent pose is always known.
        for (name, jtype, parent, child, Tshift, axis) in kin.order:
            T = self.T[parent] @ Tshift         # parent pose, then the fixed origin offset
            if jtype in Kinematics.MOVABLE:
                i = kin.index[name]
                self.n[i] = T[:3, :3] @ axis    # joint axis expressed in the world
                self.p[i] = T[:3, 3]            # joint location in the world
                M = np.eye(4)                   # the joint's own motion:
                if jtype == 'prismatic':
                    M[:3, 3] = axis * q[i]      #   slide q along the axis
                else:
                    M[:3, :3] = Rotn(axis, q[i])   # rotate q about the axis
                T = T @ M
            self.T[child] = T                   # pose of the child link

    def jac(self, link, p):
        '''Jv, Jw (3xN) of the world point p attached to 'link'.'''
        anc = self.kin.ancestors[link]          # joints that move this link
        rev = anc & ~self.kin.isprism           # ... the revolute ones
        pri = anc & self.kin.isprism            # ... the prismatic ones
        Jv = np.zeros((3, self.kin.N))          # linear velocity columns
        Jw = np.zeros((3, self.kin.N))          # angular velocity columns
        Jv[:, rev] = cross(self.n[rev], p - self.p[rev]).T   # n x (p - p_joint)
        Jw[:, rev] = self.n[rev].T                           # rotation about n
        Jv[:, pri] = self.n[pri].T                           # sliding along n
        return Jv, Jw                           # other columns stay zero

    def point(self, link, offset):
        '''World position of a point given in the link frame.'''
        T = self.T[link]
        return T[:3, :3] @ offset + T[:3, 3]    # rotate the offset, then translate

    def _massdata(self, links):
        '''Masses, ancestor masks and COM offsets for a set of links (cached).'''
        key = tuple(links) if links else None   # None means "all links with mass"
        cache = self.kin.__dict__.setdefault('_mcache', {})   # shared across FK objects
        if key not in cache:
            ls = list(links) if links else list(self.kin.mass)
            m = np.array([self.kin.mass[l] for l in ls])                          # (L,)
            A = np.array([self.kin.ancestors[l] for l in ls], dtype=float)        # (L,N)
            off = np.array([self.kin.comoff[l] for l in ls])                      # (L,3)
            cache[key] = (ls, m, A, off)
        return cache[key]

    def com(self, links=None):
        '''Center of mass: mass-weighted average of the link COMs.'''
        ls, m, A, off = self._massdata(links)
        # World position of each link's own COM.
        c = np.array([self.T[l][:3, :3] @ o + self.T[l][:3, 3] for l, o in zip(ls, off)])
        return m @ c / m.sum()

    def comjac(self, links=None):
        '''3xN Jacobian of the center of mass.

           For joint j, only the mass "below" it (the links it moves) shifts.
           With M_j = that mass and S_j = sum of m*c over those links:
             revolute:   column = n_j x (S_j - M_j p_j) / M
             prismatic:  column = n_j M_j / M
        '''
        ls, m, A, off = self._massdata(links)
        c = np.array([self.T[l][:3, :3] @ o + self.T[l][:3, 3] for l, o in zip(ls, off)])
        Mj = A.T @ m                            # mass below each joint
        Sj = A.T @ (m[:, None] * c)             # mass-weighted COM sum below
        J = np.where(self.kin.isprism[:, None], self.n * Mj[:, None],
                     cross(self.n, Sj - self.p * Mj[:, None]))
        return J.T / m.sum()                    # (3,N), normalized by total mass
