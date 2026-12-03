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

import math
import numpy as np
import xml.etree.ElementTree as ET


def Rrpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def Rotn(n, a):
    '''Rodrigues: rotation by angle a about unit axis n.'''
    x, y, z = float(n[0]), float(n[1]), float(n[2])
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return np.array([[c + x*x*C,   x*y*C - z*s, x*z*C + y*s],
                     [y*x*C + z*s, c + y*y*C,   y*z*C - x*s],
                     [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


def cross(a, b):
    '''Fast cross product of 3-vectors (or rows of Nx3 arrays).'''
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 1 and b.ndim == 1:
        return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                         a[0]*b[1] - a[1]*b[0]])
    a, b = np.broadcast_arrays(np.atleast_2d(a), np.atleast_2d(b))
    return np.stack([a[:, 1]*b[:, 2] - a[:, 2]*b[:, 1],
                     a[:, 2]*b[:, 0] - a[:, 0]*b[:, 2],
                     a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]], axis=1)


def _floats(text, default):
    return [float(v) for v in (text if text is not None else default).split()]


class Kinematics:
    MOVABLE = ('revolute', 'continuous', 'prismatic')

    def __init__(self, urdf_xml):
        root = ET.fromstring(urdf_xml)

        # Links: mass and COM offset (in the link frame).
        self.links = [l.get('name') for l in root.findall('link')]
        self.mass, self.comoff = {}, {}
        for l in root.findall('link'):
            inr = l.find('inertial')
            if inr is not None and inr.find('mass') is not None:
                o = inr.find('origin')
                self.mass[l.get('name')] = float(inr.find('mass').get('value'))
                self.comoff[l.get('name')] = np.array(
                    _floats(o.get('xyz') if o is not None else None, '0 0 0'))

        # Joints.
        self.joints = []                # (name, type, parent, child, T, axis)
        self.jointnames, lower, upper = [], [], []
        for j in root.findall('joint'):
            o = j.find('origin')
            T = np.eye(4)
            T[:3, :3] = Rrpy(*_floats(o.get('rpy') if o is not None else None, '0 0 0'))
            T[:3, 3] = _floats(o.get('xyz') if o is not None else None, '0 0 0')
            a = j.find('axis')
            axis = np.array(_floats(a.get('xyz') if a is not None else None, '1 0 0'))
            axis = axis / np.linalg.norm(axis)
            jtype = j.get('type')
            self.joints.append((j.get('name'), jtype, j.find('parent').get('link'),
                                j.find('child').get('link'), T, axis))
            if jtype in self.MOVABLE:
                self.jointnames.append(j.get('name'))
                lim = j.find('limit')
                lower.append(float(lim.get('lower', -np.pi)) if lim is not None else -np.pi)
                upper.append(float(lim.get('upper',  np.pi)) if lim is not None else np.pi)
        self.index = {n: i for i, n in enumerate(self.jointnames)}
        self.qmin, self.qmax = np.array(lower), np.array(upper)
        self.N = len(self.jointnames)

        # Tree: parent joint of each link, processing order (parents first),
        # and which movable joints lie above each link.
        self.parentjoint = {j[3]: j for j in self.joints}
        children = {}
        for j in self.joints:
            children.setdefault(j[2], []).append(j)
        roots = [l for l in self.links if l not in self.parentjoint]
        self.order = []                 # joints, parents before children
        stack = list(roots)
        while stack:
            link = stack.pop()
            for j in children.get(link, []):
                self.order.append(j)
                stack.append(j[3])
        self.ancestors = {l: np.zeros(self.N, dtype=bool) for l in roots}
        for j in self.order:
            m = self.ancestors[j[2]].copy()
            if j[1] in self.MOVABLE:
                m[self.index[j[0]]] = True
            self.ancestors[j[3]] = m
        self.isprism = np.array([self.joints_by_name(n)[1] == 'prismatic'
                                 for n in self.jointnames])

    def joints_by_name(self, name):
        return next(j for j in self.joints if j[0] == name)

    def fk_all(self, q):
        return FK(self, q)

    # Compatibility: pose + 6xN Jacobian of a link origin.
    def fkin(self, q, link):
        fk = FK(self, q)
        T = fk.T[link]
        Jv, Jw = fk.jac(link, T[:3, 3])
        return T, np.vstack([Jv, Jw])


class FK:
    '''Forward kinematics of every link for one joint vector q.'''
    def __init__(self, kin, q):
        self.kin = kin
        self.T = {}
        self.n = np.zeros((kin.N, 3))           # joint axes (world)
        self.p = np.zeros((kin.N, 3))           # joint positions (world)
        for l in kin.links:
            if l not in kin.parentjoint:
                self.T[l] = np.eye(4)
        for (name, jtype, parent, child, Tshift, axis) in kin.order:
            T = self.T[parent] @ Tshift
            if jtype in Kinematics.MOVABLE:
                i = kin.index[name]
                self.n[i] = T[:3, :3] @ axis
                self.p[i] = T[:3, 3]
                M = np.eye(4)
                if jtype == 'prismatic':
                    M[:3, 3] = axis * q[i]
                else:
                    M[:3, :3] = Rotn(axis, q[i])
                T = T @ M
            self.T[child] = T

    def jac(self, link, p):
        '''Jv, Jw (3xN) of the world point p attached to 'link'.'''
        anc = self.kin.ancestors[link]
        rev = anc & ~self.kin.isprism
        pri = anc & self.kin.isprism
        Jv = np.zeros((3, self.kin.N))
        Jw = np.zeros((3, self.kin.N))
        Jv[:, rev] = cross(self.n[rev], p - self.p[rev]).T
        Jw[:, rev] = self.n[rev].T
        Jv[:, pri] = self.n[pri].T
        return Jv, Jw

    def point(self, link, offset):
        '''World position of a point given in the link frame.'''
        T = self.T[link]
        return T[:3, :3] @ offset + T[:3, 3]

    def _massdata(self, links):
        key = tuple(links) if links else None
        cache = self.kin.__dict__.setdefault('_mcache', {})
        if key not in cache:
            ls = list(links) if links else list(self.kin.mass)
            m = np.array([self.kin.mass[l] for l in ls])
            A = np.array([self.kin.ancestors[l] for l in ls], dtype=float)
            off = np.array([self.kin.comoff[l] for l in ls])
            cache[key] = (ls, m, A, off)
        return cache[key]

    def com(self, links=None):
        ls, m, A, off = self._massdata(links)
        c = np.array([self.T[l][:3, :3] @ o + self.T[l][:3, 3] for l, o in zip(ls, off)])
        return m @ c / m.sum()

    def comjac(self, links=None):
        ls, m, A, off = self._massdata(links)
        c = np.array([self.T[l][:3, :3] @ o + self.T[l][:3, 3] for l, o in zip(ls, off)])
        Mj = A.T @ m                            # mass below each joint
        Sj = A.T @ (m[:, None] * c)             # mass-weighted COM sum below
        J = np.where(self.kin.isprism[:, None], self.n * Mj[:, None],
                     cross(self.n, Sj - self.p * Mj[:, None]))
        return J.T / m.sum()
