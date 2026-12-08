from glob import glob
import os
from setuptools import find_packages, setup

package_name = "sat_tracker"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Zachary McMullan",
    maintainer_email="zacharymcmullan@example.com",
    description="Offline-first satellite tracking and UR7e laser pointing controller",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ephemeris_manager_node = sat_tracker.ephemeris_manager_node:main",
            "pointing_controller_node = sat_tracker.pointing_controller_node:main",
            "calibrate_gripper = sat_tracker.robotiq_gripper:main",
        ],
    },
)
