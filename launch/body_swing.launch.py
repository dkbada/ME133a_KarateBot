"""G1 whole-body sword swing at a moving straw-dummy target.

   ros2 launch karate body_swing.launch.py                  # 23 DOF, feet side by side
   ros2 launch karate body_swing.launch.py stance:=left     # left foot forward
   ros2 launch karate body_swing.launch.py stance:=right    # right foot forward
   ros2 launch karate body_swing.launch.py model:=29        # 29-DOF G1 (wrists + waist bend)
   ros2 launch karate body_swing.launch.py model:=29 stance:=right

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
    model  = LaunchConfiguration('model').perform(context)
    stance = LaunchConfiguration('stance').perform(context)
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

    # Our node: whole-body IK, publishes /joint_states.  Both options are
    # passed on as ROS parameters.
    node_body_swing = Node(
        name       = 'body_swing',
        package    = 'karate',
        executable = 'body_swing',
        output     = 'screen',
        parameters = [{'model': model, 'stance': stance}])

    return [node_robot_state_publisher, node_rviz, node_body_swing]


def generate_launch_description():
    return LaunchDescription([
        # Declare model:=... and stance:=... (defaults: 23 DOF, feet side by side).
        DeclareLaunchArgument('model', default_value='23',
                              description="robot model: 23 or 29 (DOF)"),
        DeclareLaunchArgument('stance', default_value='parallel',
                              description="parallel, left or right (foot forward)"),
        OpaqueFunction(function=launch_nodes),
    ])
