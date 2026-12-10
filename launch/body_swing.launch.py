"""G1 whole-body sword swing at a moving straw-dummy target.

   ros2 launch karate body_swing.launch.py                  # 23-DOF G1
   ros2 launch karate body_swing.launch.py model:=29        # 29-DOF G1 (wrists + waist bend)
   ros2 launch karate body_swing.launch.py ablate:=edge     # switch off a task (or 'edge,face')
   ros2 launch karate body_swing.launch.py targets:=1,3,5   # only these targets

This starts
  1) RVIZ, ready to view the robot
  2) The robot_state_publisher to broadcast the robot model
  3) The body_swing node (whole-body IK), publishing the joint states
"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir   # find installed files

from launch                            import LaunchDescription
from launch.actions                    import DeclareLaunchArgument   # command-line options
from launch.actions                    import OpaqueFunction          # read options at launch time
from launch.actions                    import Shutdown                # stop everything on exit
from launch.substitutions              import LaunchConfiguration     # read an option
from launch_ros.actions                import Node

# URDF for each robot model (same table as karate/wholebody.py MODELS).
URDFS = {'23': 'g1_23dof_sword.urdf', '29': 'g1_29dof_sword.urdf'}


def launch_nodes(context):
    # Resolve the options now, so the matching URDF can be loaded.
    model   = LaunchConfiguration('model').perform(context)
    ablate  = LaunchConfiguration('ablate').perform(context)
    targets = LaunchConfiguration('targets').perform(context)
    if model not in URDFS:
        raise RuntimeError(f"model must be one of {tuple(URDFS)}, not '{model}'")

    # Locate the RVIZ configuration and URDF files.
    rvizcfg = os.path.join(pkgdir('utils'),  'rviz', 'viewurdfplus.rviz')
    urdf    = os.path.join(pkgdir('karate'), 'urdf', URDFS[model])

    # Load the robot's URDF file (XML).
    with open(urdf, 'r') as file:
        robot_description = file.read()

    # Turns /joint_states + the URDF into TF frames for every link.
    node_robot_state_publisher = Node(
        name       = 'robot_state_publisher',
        package    = 'robot_state_publisher',
        executable = 'robot_state_publisher',
        output     = 'screen',
        parameters = [{'robot_description': robot_description}])

    # The viewer.  Closing its window shuts down the whole launch.
    node_rviz = Node(
        name       = 'rviz',
        package    = 'rviz2',
        executable = 'rviz2',
        output     = 'screen',
        arguments  = ['-d', rvizcfg],
        on_exit    = Shutdown())

    # Our node: whole-body IK, publishes /joint_states.  The options are
    # passed on as ROS parameters.
    node_body_swing = Node(
        name       = 'body_swing',
        package    = 'karate',
        executable = 'body_swing',
        output     = 'screen',
        parameters = [{'model': model, 'ablate': ablate, 'targets': targets}])

    return [node_robot_state_publisher, node_rviz, node_body_swing]


def generate_launch_description():
    return LaunchDescription([
        # Declare model:=..., ablate:=..., targets:=... (defaults: 23 DOF,
        # nothing switched off, all targets).
        DeclareLaunchArgument('model', default_value='23',
                              description="robot model: 23 or 29 (DOF)"),
        DeclareLaunchArgument('ablate', default_value='',
                              description="tasks to switch off, comma-separated: "
                              "swing, plane, edge, face, comc, elbowdown, elbowout, wrist, keepout"),
        DeclareLaunchArgument('targets', default_value='',
                              description="target numbers to cycle through, e.g. 1,3,5 (default: all)"),
        OpaqueFunction(function=launch_nodes),
    ])
