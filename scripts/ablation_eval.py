#!/usr/bin/env python3
'''ablation_eval.py - offline ablation study of the whole-body IK.

   For one robot model, runs the baseline and then each secondary task
   switched off (see ABLATIONS in karate/wholebody.py), all in simulation
   (no ROS needed, fixed 10 ms steps, so runs are repeatable).  Every step it
   records the quantity each task controls, then saves:

     <out>/<model>/summary.png      one bar chart per measure, every ablation
     <out>/<model>/task_<name>.png  baseline vs. that task switched off, over
                                    time (phases shaded): why it is needed
     <out>/<model>/summary.csv      the numbers behind summary.png
     <out>/<model>/<name>.npz       the raw time series of each run

   Usage (from anywhere; the workspace does not need to be sourced):
     python3 scripts/ablation_eval.py                  # 23 DOF, all tasks
     python3 scripts/ablation_eval.py --model 29
     python3 scripts/ablation_eval.py --model 23 --tasks edge,elbowout --targets 1-4
     python3 scripts/ablation_eval.py --jobs 4         # parallel runs
'''

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../karate
sys.path.insert(0, PKG)

# The same 12 targets as karate/body_swing.py (head position, x fwd, y left, z up).
TARGETS = [(0.84, 0.00, 1.31), (1.05, 0.00, 1.25), (0.80, 0.00, 1.00), (0.78, 0.35, 1.25),
           (1.00, -0.30, 1.10), (0.65, 0.00, 1.55), (1.20, 0.00, 1.20), (1.20, 0.30, 1.15),
           (1.20, -0.30, 1.15), (1.30, 0.00, 1.00), (1.40, 0.00, 1.20), (1.55, 0.00, 1.20)]

# Torso mesh bounding box in the torso frame (from torso_link.STL), for the
# forearm-in-torso check; and simple shapes for the sword-in-body check.
TORSO_BOX = (np.array([-0.067, -0.108, -0.01]), np.array([0.084, 0.108, 0.30]))
FOREARM_R = 0.04


def closest_points(p1, q1, p2, q2):
    '''Closest points between two segments (either may be a point).'''
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return p1, p2
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            s, t = np.clip(-c / a, 0, 1), 0.0
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = np.clip(-c / a, 0, 1), 0.0
            elif t > 1:
                s, t = np.clip((b - c) / a, 0, 1), 1.0
    return p1 + d1 * s, p2 + d2 * t


def run(model, task, target_ids):
    '''Simulate one configuration; returns a dict of per-step series + hits.'''
    import karate.wholebody as WB
    if task != 'none':
        WB.apply_ablation([task])
    urdf = open(os.path.join(PKG, 'urdf', WB.MODELS[model]['urdf'])).read()
    ik = WB.WholeBodyIK(urdf)
    K = ik.kin
    targets = [TARGETS[i - 1] for i in target_ids]
    _, qr = ik.startup(targets[0])
    Th, _, _ = ik.tool(qr)
    sc = WB.SwingScript(ik, targets, Th[:3, 3], np.degrees(np.arctan2(Th[0, 2], Th[2, 2])),
                        horizontal=True, qready=qr)
    poly = ik.support_polygon([ik.feet[f] for f in WB.FEET])
    wristlink = '{s}_wrist_roll_rubber_hand' if model == '23' else '{s}_wrist_roll_link'
    wristj = ([K.index[f'{s}_{j}_joint'] for s in ('left', 'right')
               for j in ('wrist_pitch', 'wrist_yaw')] if model == '29' else [])

    def P(fk, link, off=(0, 0, 0)):
        return fk.T[link][:3, :3] @ np.array(off, float) + fk.T[link][:3, 3]

    S = {k: [] for k in ('t', 'k', 'phase', 'cut_err', 'grip', 'foot', 'com_margin', 'lean',
                         'side_lean', 'blade_err', 'out_of_plane', 'edge_err', 'face_err',
                         'elbow_out', 'elbow_up', 'keepout', 'wrist', 'sword_pen', 'forearm_in')}
    hits = {}
    q, dt, t = qr.copy(), 0.01, 0.0
    lo, hi = TORSO_BOX
    for _ in range(int(sc.period * len(targets) / dt)):
        tgt, name, g = sc.goal(t, dt)
        q = ik.target_q(q, tgt)
        q = ik.step(q, dt, g, qr)
        t += dt
        k, ph, tc, T = sc.phase(t)
        fk = K.fk_all(q)
        Th, Tt = fk.T['sword_handle_link'], fk.T['torso_link']
        R, pT = Tt[:3, :3], Tt[:3, 3]
        a = Th[:3, 2]
        cut_s = g.get('cut_s', WB.CUT_S)
        pc = Th[:3, :3] @ np.array([0, 0, cut_s]) + Th[:3, 3]
        TL = fk.T[ik.hand['left']]
        ph_ = Th[:3, :3] @ np.array([0, 0, WB.LEFT_ON_HANDLE]) + Th[:3, 3]
        n = g.get('n')
        if n is None:
            n = WB.Rotz(g['psi']) @ np.array([0, 1.0, 0])
        c = fk.com(ik.robotlinks)[:2]
        fwd = R[:, 0] / np.linalg.norm(R[:, 0])
        # keep-out: smallest (distance in front - required) over the points
        ko = min(fwd @ (fk.point(l, np.array(o, float)) - pT) - WB.KEEPOUT_DIST - r
                 for _, l, o, r in WB.KEEPOUT_POINTS)
        # elbows: out from the centerline, and height above the shoulder-hand line
        eo, eu = [], []
        for s in ('left', 'right'):
            pe = fk.T[f'{s}_elbow_link'][:3, 3]
            side = (1.0 if s == 'left' else -1.0) * R[:, 1]
            eo.append(side @ (pe - pT))
            psh = fk.T[f'{s}_shoulder_pitch_link'][:3, 3]
            pha = fk.point(ik.hand[s], ik.grip[s])
            eu.append(pe[2] - 0.5 * (psh[2] + pha[2]))
        # sword in body (blade and pommel vs head, torso, pelvis, thighs)
        sword = [(P(fk, 'sword_blade_link', [0, 0, 0.05]), P(fk, 'sword_blade_link', [0, 0, 0.82]), 0.03),
                 (P(fk, 'sword_handle_link', [0, 0, -0.12]),) * 2 + (0.032,)]
        body = [(P(fk, 'head_link', [0.004, 0, 0.43]),) * 2 + (0.10,),
                (P(fk, 'torso_link', [0.01, 0, 0.04]), P(fk, 'torso_link', [0.01, 0, 0.24]), 0.09),
                (P(fk, 'pelvis', [0, 0, -0.07]),) * 2 + (0.09,)]
        body += [(P(fk, f'{s}_hip_roll_link'), P(fk, f'{s}_knee_link'), 0.06) for s in ('left', 'right')]
        pen = 0.0
        for s0, s1, sr in sword:
            for b0, b1, br in body:
                pa, pb = closest_points(s0, s1, b0, b1)
                pen = max(pen, sr + br - np.linalg.norm(pa - pb))
        # forearm (wrist half) inside the torso mesh box, either arm
        fin = 0
        for s in ('left', 'right'):
            pe, pw = P(fk, f'{s}_elbow_link'), P(fk, wristlink.format(s=s))
            for f in np.linspace(0.3, 1.0, 8):
                x = R.T @ (pe + (pw - pe) * f - pT)
                if np.all(x > lo - FOREARM_R) and np.all(x < hi + FOREARM_R):
                    fin = 1
        face = g.get('face', g['psi'])
        yaw = np.arctan2(Tt[1, 0], Tt[0, 0])
        ns = n if Th[:3, 1] @ n >= 0 else -n
        vals = dict(
            t=t, k=k, phase=ph,
            cut_err=np.linalg.norm(pc - g['cut']),
            grip=np.linalg.norm(ph_ - (TL[:3, :3] @ ik.grip['left'] + TL[:3, 3])),
            foot=max(np.linalg.norm(fk.T[f][:3, 3] - ik.feet[f][:3, 3]) for f in WB.FEET),
            com_margin=min(-(np.array([(p1 - p0)[1], -(p1 - p0)[0]]) / np.linalg.norm(p1 - p0)) @ (c - p0)
                           for p0, p1 in zip(poly, np.roll(poly, -1, axis=0))),
            lean=np.degrees(q[K.index['base_pitch_joint']]),
            side_lean=np.degrees(np.arcsin(np.clip(Tt[1, 2], -1, 1))),
            blade_err=np.degrees(np.arccos(np.clip(a @ g['a'], -1, 1))),
            out_of_plane=np.degrees(np.arcsin(np.clip(abs(a @ n), 0, 1))),
            edge_err=np.degrees(np.arccos(np.clip(abs(Th[:3, 1] @ ns), 0, 1))),
            face_err=np.degrees((face - yaw + np.pi) % (2 * np.pi) - np.pi),
            elbow_out=min(eo), elbow_up=max(eu), keepout=ko,
            wrist=np.degrees(np.abs(q[wristj])).max() if wristj else 0.0,
            sword_pen=pen, forearm_in=fin)
        for key, v in vals.items():
            S[key].append(v)
        r = hits.setdefault(k, {})
        if ph == 'hit' and tc >= T - 0.015 and 'v' not in r:
            r['v'] = np.linalg.norm(pc - tgt)
        if ph == 'hcut':
            aim, cs = sc.aim(t)
            d = np.linalg.norm(Th[:3, :3] @ np.array([0, 0, cs]) + Th[:3, 3] - aim)
            r['h'] = min(r.get('h', np.inf), d)
    out = {k: np.array(v) for k, v in S.items()}
    out['skipped'] = np.array([sc.too_close(i) for i in range(len(targets))])
    out['vmiss'] = np.array([hits.get(i, {}).get('v', np.nan) for i in range(len(targets))])
    out['hmiss'] = np.array([hits.get(i, {}).get('h', np.nan) for i in range(len(targets))])
    return task, out


def summarize(d):
    '''One row of summary numbers for a run.'''
    ok = ~d['skipped']
    v, h = d['vmiss'][ok], d['hmiss'][ok]
    return {
        'vertical hits <5cm': int(np.sum(v < 0.05)), 'horizontal hits <5cm': int(np.sum(h < 0.05)),
        'mean vertical miss (cm)': 100 * np.nanmean(v), 'mean horizontal miss (cm)': 100 * np.nanmean(h),
        'worst grip error (mm)': 1000 * d['grip'].max(), 'worst foot slip (mm)': 1000 * d['foot'].max(),
        'smallest COM margin (cm)': 100 * d['com_margin'].min(),
        'max forward lean (deg)': np.abs(d['lean']).max(),
        'max side lean (deg)': np.abs(d['side_lean']).max(),
        'deepest sword in body (cm)': 100 * d['sword_pen'].max(),
        'time sword in body (%)': 100 * np.mean(d['sword_pen'] > 0),
        'time forearm in torso (%)': 100 * np.mean(d['forearm_in']),
        'time wrist past 45 deg (%)': 100 * np.mean(d['wrist'] > 45),
    }


# For each task: (signal key, label, scale, reference line(s), what it shows).
TASK_PLOTS = {
    'swing':     [('blade_err', 'blade direction error (deg)', 1, [], 'blade follows its planned angle')],
    'plane':     [('out_of_plane', 'blade out of the swing plane (deg)', 1, [0], 'blade stays in the swing plane')],
    'edge':      [('lean', 'forward lean (deg)', 1, [0], 'the body stays upright'),
                  ('edge_err', 'edge misalignment (deg)', 1, [0], 'the edge leads the cut')],
    'face':      [('face_err', 'chest heading error (deg)', 1, [0], 'the chest faces the target'),
                  ('forearm_in', 'forearm inside torso (0/1)', 1, [], 'arms stay clear of the chest')],
    'comc':      [('com_margin', 'COM margin inside the feet (cm)', 100, [4.0], 'the COM stays well inside the feet')],
    'elbowdown': [('elbow_up', 'elbow above shoulder-hand line (cm)', 100, [-3.0], 'elbows stay down')],
    'elbowout':  [('elbow_out', 'elbow out from the centerline (cm)', 100, [16.0], 'elbows stay out from the body'),
                  ('forearm_in', 'forearm inside torso (0/1)', 1, [], 'arms stay clear of the chest')],
    'keepout':   [('keepout', 'closest point in front of the plane (cm)', 100, [0], 'sword and wrists stay in front'),
                  ('sword_pen', 'sword inside the body (cm)', 100, [0], 'the sword never enters the body')],
    'wrist':     [('wrist', 'largest wrist pitch/yaw (deg)', 1, [15, 45], 'wrists stay nearly straight')],
}
PHASE_COLORS = {'raise': '#fde2e2', 'pause': '#fde2e2', 'strike': '#f8b4b4', 'hit': '#f8b4b4',
                'wind': '#d6e4ff', 'hpause': '#d6e4ff', 'hcut': '#a9c4ff', 'hhold': '#a9c4ff'}


def shade_phases(ax, d, tmax):
    '''Shade strike (red) and horizontal cut (blue) phases.'''
    ph, t = d['phase'], d['t']
    start = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[start]:
            if ph[start] in PHASE_COLORS and t[start] < tmax:
                ax.axvspan(t[start], min(t[i - 1], tmax), color=PHASE_COLORS[ph[start]], lw=0)
            start = i


def plot_task(task, base, abl, model, path, tmax):
    import matplotlib.pyplot as plt
    rows = TASK_PLOTS[task]
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 3.2 * len(rows)), squeeze=False)
    for ax, (key, label, scale, refs, what) in zip(axes[:, 0], rows):
        shade_phases(ax, base, tmax)
        for d, lab, col in ((base, 'baseline (all tasks on)', 'tab:green'),
                            (abl, f"'{task}' switched off", 'tab:red')):
            m = d['t'] <= tmax
            ax.plot(d['t'][m], d[key][m] * scale, color=col, lw=1.4, label=lab)
        for r in refs:
            ax.axhline(r, color='k', ls='--', lw=0.8)
        ax.set_ylabel(label)
        ax.set_title(f'{what}', fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
    axes[-1, 0].set_xlabel('time (s)   [red bands: vertical strike, blue: horizontal cut]')
    fig.suptitle(f"G1 {model} DOF: why '{task}' is needed", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_summary(rows, model, path):
    import matplotlib.pyplot as plt
    names = list(rows)
    metrics = list(next(iter(rows.values())))
    cols = 4
    nr = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(4.2 * cols, 3.0 * nr))
    for ax, met in zip(axes.flat, metrics):
        vals = [rows[n][met] for n in names]
        colors = ['tab:green' if n == 'none' else 'tab:gray' for n in names]
        ax.bar(range(len(names)), vals, color=colors)
        ax.axhline(rows['none'][met], color='tab:green', ls='--', lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(['baseline' if n == 'none' else n for n in names], rotation=60, fontsize=7)
        ax.set_title(met, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis('off')
    fig.suptitle(f'G1 {model} DOF ablation: each bar = that task switched off (green = baseline)', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def parse_targets(s):
    ids = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            ids += list(range(int(a), int(b) + 1))
        elif part:
            ids.append(int(part))
    return ids


def main():
    import karate.wholebody as WB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='23', choices=list(WB.MODELS))
    ap.add_argument('--tasks', default='', help='comma-separated (default: all that apply)')
    ap.add_argument('--targets', default='1-12', help="e.g. '1-4' or '1,3,5' (default 1-12)")
    ap.add_argument('--out', default=os.path.join(PKG, 'ablation_results'))
    ap.add_argument('--jobs', type=int, default=4, help='parallel runs (default 4)')
    ap.add_argument('--plot-seconds', type=float, default=60.0,
                    help='time window of the per-task plots (default 60 s)')
    args = ap.parse_args()

    tasks = [t for t in args.tasks.split(',') if t] or \
        [t for t in WB.ABLATIONS if not (t == 'wrist' and args.model != '29')]
    ids = parse_targets(args.targets)
    out = os.path.join(args.out, args.model)
    os.makedirs(out, exist_ok=True)
    print(f'G1 {args.model} DOF: baseline + {len(tasks)} ablations, targets {ids}, {args.jobs} at a time')

    results = {}
    ctx = mp.get_context('spawn')       # fresh process per run: ablations stay separate
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as ex:
        futs = [ex.submit(run, args.model, t, ids) for t in ['none'] + tasks]
        for f in futs:
            task, data = f.result()
            results[task] = data
            np.savez_compressed(os.path.join(out, f'{task}.npz'), **data)
            print(f'  done: {task}')

    rows = {t: summarize(results[t]) for t in ['none'] + tasks}
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        metrics = list(rows['none'])
        w.writerow(['task switched off'] + metrics)
        for t, r in rows.items():
            w.writerow(['baseline' if t == 'none' else t] + [f'{r[m]:.2f}' for m in metrics])
    plot_summary(rows, args.model, os.path.join(out, 'summary.png'))
    for t in tasks:
        if t in TASK_PLOTS:
            plot_task(t, results['none'], results[t], args.model,
                      os.path.join(out, f'task_{t}.png'), args.plot_seconds)
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
