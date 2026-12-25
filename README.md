# KarateBot: whole-body control of a simulated humanoid

![A simulated Unitree G1 humanoid strikes and cuts a straw dummy with a two-handed sword](docs/demo.gif)

A simulated Unitree G1 humanoid reaches a target dummy with a two-handed sword (bimanual tool manipulation) while keeping its balance and avoiding self-collision. Every joint, from the feet to the hands, is solved together by one inverse kinematics (IK) controller running at 100 Hz in ROS 2 and shown in RViz.

This is a kinematic simulation. There is no dynamics model and it has not run on a physical robot.

## Results

One pass over 13 target positions, with a vertical strike and a horizontal cut at each. The targets range from easy to deliberately impossible, including one inside the robot and several out of reach.

| | 23-DOF model | 29-DOF model |
|---|---|---|
| Time the sword overlaps the body | 0.6% | **0.1%** |
| Deepest sword overlap | 7.5 cm | 0.8 cm |
| Smallest balance margin (center of mass inside the feet) | 2.9 cm | 3.0 cm |
| Worst two-handed grip error | 18.1 mm | 20.2 mm |
| Worst foot slip | 12.9 mm | 5.9 mm |
| Vertical strikes within 5 cm | 5 of 13 | 5 of 13 |

**What the keep-out plane does.** This constraint keeps the sword and wrists in front of the torso. With it switched off on the 29-DOF model, the sword passes through the body on 9 of the 13 targets and overlaps it 36% of the time instead of 0.1%.

![Sword overlap with the keep-out plane on and off](ablation_results/29/task_keepout.png)

We switched off nine control tasks one at a time to see what each contributes. All plots and numbers are in [`ablation_results/`](ablation_results).

## How it works

Each 10 ms step solves for all joint velocities at once: 29 or 35 columns, including a 6-DOF virtual floating base that lets the pelvis move freely.

1. **Must hold (strict priority):** feet planted, both hands on the handle, and the keep-out plane when the sword or wrists get close to the torso.
2. **Best effort (weighted least squares in the remaining null space):** balance, blade position and angle, elbow placement, chest heading and posture.

Damped least squares keeps the motion stable near singular poses, and joints that reach a limit are held there while the rest are solved again. Strikes follow quintic trajectories.

## Run it

Needs ROS 2 Jazzy, NumPy and SciPy. The launch files also use the RViz layout `viewurdfplus.rviz` from the Caltech ME 133a course package `utils`, which is not in this repository.

```bash
cd ~/robotws        # your ROS 2 workspace, with this repository in src/
colcon build --symlink-install --packages-select karate
source install/setup.bash

ros2 launch karate body_swing.launch.py                   # 23-DOF model
ros2 launch karate body_swing.launch.py model:=29         # 29-DOF model
ros2 launch karate body_swing.launch.py targets:=1,3,5    # only these targets
ros2 launch karate body_swing.launch.py ablate:=keepout   # switch a task off
ros2 launch karate view_g1_sword.launch.py                # joint sliders
```

The ablation study needs no ROS, only `numpy`, `scipy` and `matplotlib`:

```bash
python3 scripts/ablation_eval.py --model 29
```

## Code

| File | What it does |
|---|---|
| `karate/g1kin.py` | Forward kinematics, Jacobians and center of mass from the URDF |
| `karate/wholebody.py` | Whole-body IK, startup motion and swing trajectories |
| `karate/body_swing.py` | ROS 2 node for the main demo |
| `karate/interactive.py` | Drag the sword handle in RViz |
| `scripts/ablation_eval.py` | Offline ablation study |
| `urdf/` | 23-DOF and 29-DOF G1 with sword, target and floating base |

## Troubleshooting

- **RViz crashes with `symbol lookup error ... libpthread`** from the VS Code (snap) terminal: run `unset GTK_PATH` first, or use a normal terminal.
- **Robot missing in RViz:** set *Global Options → Fixed Frame* to `world` and check that `install/setup.bash` is sourced.
- **Run one launch file at a time.** They all publish `/joint_states`.

## Team

Final project for Caltech ME 133a, December 2026.

- **Dami Kim:** robot models and floating base, forward and inverse kinematics, posture and keep-out plane tasks, ablation study.
- **Jilly Choi:** most of the edge-case testing and weight tuning.
- **Together:** choice and priority of the control tasks.

Robot meshes and the base G1 models are from Unitree.
