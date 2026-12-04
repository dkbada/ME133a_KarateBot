# ME133a_KarateBot

A Unitree G1 humanoid holding a sword with both hands, swinging at a straw
training dummy. Two robot models are available: the 23-DOF G1 (default) and
the 29-DOF G1 (adds wrist pitch/yaw and waist roll/pitch). Everything runs in
RViz (ROS 2 Jazzy).

## Build (once, and after adding or renaming files)

```bash
cd ~/robotws
colcon build --symlink-install --packages-select karate
source install/setup.bash
```

With `--symlink-install`, edits to existing Python files take effect without
rebuilding. Run `source install/setup.bash` in every new terminal.

## Run

Main demo: whole-body swing at a moving target (all joints, including legs and waist):

```bash
ros2 launch karate body_swing.launch.py                  # feet together
ros2 launch karate body_swing.launch.py stance:=left     # left foot steps forward
ros2 launch karate body_swing.launch.py stance:=right    # right foot steps forward
```

Add `model:=29` to any of these for the 29-DOF G1, for example:

```bash
ros2 launch karate body_swing.launch.py model:=29
ros2 launch karate body_swing.launch.py model:=29 stance:=right
```

In every stance, each target gets a vertical strike (to the head) and then a
horizontal cut (right to left, through the neck).

The robot plans its startup (about 5 s), steps into the stance, then attacks
12 targets in turn and repeats. Each hit is logged in the terminal, with the
miss distance and how much the body leaned, twisted and bent its legs.

Other launch files:

```bash
ros2 launch karate swing.launch.py          # arms-only vertical swing (body fixed)
ros2 launch karate view_g1_sword.launch.py  # static model with joint sliders
```

To run just a node, without RViz (for example to check the log output):

```bash
ros2 run karate body_swing --ros-args -p stance:=parallel
ros2 run karate body_swing --ros-args -p model:=29 -p stance:=left
ros2 run karate swing
```

## Troubleshooting

- **RViz crashes with `symbol lookup error ... libpthread`** when launched from the
  VS Code terminal (snap version of VS Code). Run from a normal terminal, or
  first run `unset GTK_PATH`.
- **Robot missing in RViz:** set *Global Options → Fixed Frame* to `world`, and
  make sure `install/setup.bash` was sourced so the meshes are found.
- **Only run one launch at a time.** They all publish `/joint_states` and would
  fight over the robot's pose.

## Files

| File | What it is |
|---|---|
| `urdf/g1_23dof_sword.urdf` | 23-DOF G1 + sword (fixed to the right hand) + straw dummy target, with a virtual floating base |
| `urdf/g1_29dof_sword.urdf` | Same for the 29-DOF G1 (3-joint wrists, waist that also bends) |
| `karate/g1kin.py` | Forward kinematics, Jacobians and center of mass, read from the URDF |
| `karate/wholebody.py` | Whole-body IK (one weighted least-squares over all joints), stances, swing scripts |
| `karate/body_swing.py` | ROS node for the whole-body demo (`model` and `stance` parameters, target list) |
| `karate/swingplanner.py`, `karate/swing.py` | Arms-only two-handed grip planner and its node (23 DOF only) |
| `launch/*.launch.py` | Launch files above |
| `meshes/` | G1 STL meshes (from Unitree's `unitree_ros`) |
