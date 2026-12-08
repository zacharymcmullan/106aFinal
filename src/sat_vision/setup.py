from glob import glob

from setuptools import find_packages, setup

package_name = 'sat_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-afu',
    maintainer_email='bpeddi@berkeley.edu',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'cloud_detector = sat_vision.cloud_detector_node:main',
            'depth_processor = sat_vision.depth_processor_node:main',
            'static_tf = sat_vision.static_tf_node:main',
            'obstruction_checker = sat_vision.obstruction_checker_node:main',
        ],
    },
)
