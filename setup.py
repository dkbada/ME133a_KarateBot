from setuptools import find_packages, setup
from glob import glob

package_name = 'karate'

# Files copied from src -> install (share/karate/...).
otherfiles = [
    ('share/' + package_name + '/launch', glob('launch/*')),   # launch files
    ('share/' + package_name + '/urdf',   glob('urdf/*')),     # robot + sword + target URDF
    ('share/' + package_name + '/meshes', glob('meshes/*')),   # G1 STL meshes
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),     # the karate/ Python package
    data_files=[
        # Register the package with ament so ROS can find it.
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]+otherfiles,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@todo.todo',
    description='ME133a KarateBot',
    license='TODO: License declaration',
    # Executables: 'ros2 run karate <name>' runs module:function.
    entry_points={
        'console_scripts': [
            'swing = karate.swing:main',              # arms-only swing (table playback)
            'body_swing = karate.body_swing:main',    # whole-body IK swing
            'interactive = karate.interactive:main',
        ],
    },
)
