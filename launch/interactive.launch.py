'''Launch a neutral two-hand handle manipulation test in RViz.'''
import os
import xml.etree.ElementTree as ET
from ament_index_python.packages import get_package_share_directory as pkgdir
from launch import LaunchDescription
from launch.actions import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    urdf = os.path.join(pkgdir('karate'), 'urdf', 'g1_29dof_sword.urdf')
    root = ET.parse(urdf).getroot()
    # Retain link/joint names for the existing IK, but remove non-handle
    # attachment geometry and mass, as well as the dummy visualization.
    for link in root.findall('link'):
        name = link.get('name')
        if name.startswith('target') or (name.startswith('sword_') and name != 'sword_handle_link'):
            for part in list(link):
                if part.tag in ('visual', 'collision', 'inertial'):
                    link.remove(part)
    xml = ET.tostring(root, encoding='unicode')
    cfg = os.path.join(pkgdir('utils'), 'rviz', 'viewurdfplus.rviz')
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': xml}], output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', cfg],
             output='screen', on_exit=Shutdown()),
        Node(package='karate', executable='interactive',
             parameters=[{'robot_description': xml}], output='screen'),
    ])
