"""Simplified presentation launch: real UR7e + real laser IO + vision (no camera/UR driver)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    declare_args = [
        DeclareLaunchArgument(
            "dry_run_io",
            default_value="false",
            description="Disable dry-run to actuate the real laser gripper",
        ),
        DeclareLaunchArgument(
            "offline_only",
            default_value="false",
            description="Download latest CelesTrak OMM CSV online (falls back to cache if offline)",
        ),
        DeclareLaunchArgument(
            "require_tracking",
            default_value="true",
            description="Only confirm obstructions while pointing controller is TRACKING",
        ),
    ]

    sat_tracker_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("sat_tracker"), "launch", "sat_tracker.launch.py"]
            )
        ),
        launch_arguments={
            "start_ur_driver": "false",
            "use_mock_hardware": "false",
            "dry_run_io": LaunchConfiguration("dry_run_io"),
            "offline_only": LaunchConfiguration("offline_only"),
            "enable_vision": "true",
            "start_camera": "false",
            "require_tracking": LaunchConfiguration("require_tracking"),
        }.items(),
    )

    return LaunchDescription([*declare_args, sat_tracker_launch])
