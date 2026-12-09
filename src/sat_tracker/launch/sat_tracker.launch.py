"""Launch ephemeris_manager_node, pointing_controller_node, and optionally ur_robot_driver."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    params_default = PathJoinSubstitution(
        [FindPackageShare("sat_tracker"), "config", "tracker_params.yaml"]
    )
    vision_params_default = PathJoinSubstitution(
        [FindPackageShare("sat_vision"), "config", "vision_params.yaml"]
    )

    declare_args = [
        DeclareLaunchArgument(
            "start_ur_driver",
            default_value="true",
            description="Include ur_robot_driver/launch/ur_control.launch.py",
        ),
        DeclareLaunchArgument(
            "ur_type",
            default_value="ur7e",
            description="UR model type passed to ur_robot_driver (e.g. ur7e, ur5e)",
        ),
        DeclareLaunchArgument(
            "robot_ip",
            default_value="192.168.56.101",
            description="UR controller IP (ignored when use_mock_hardware:=true)",
        ),
        DeclareLaunchArgument(
            "use_mock_hardware",
            default_value="true",
            description="Run ur_robot_driver with ros2_control mock hardware",
        ),
        DeclareLaunchArgument(
            "launch_rviz",
            default_value="true",
            description="Launch RViz alongside ur_control.launch.py",
        ),
        DeclareLaunchArgument(
            "params_file",
            default_value=params_default,
            description="Path to sat_tracker YAML parameter file",
        ),
        DeclareLaunchArgument(
            "dry_run_io",
            default_value="true",
            description="Log laser SetIO commands instead of calling hardware service",
        ),
        DeclareLaunchArgument(
            "offline_only",
            default_value="false",
            description="Disable CelesTrak network downloads and require cached CSV",
        ),
        DeclareLaunchArgument(
            "use_sim_time_offset",
            default_value="false",
            description="Enable rehearsal time-warp in ephemeris_manager_node",
        ),
        DeclareLaunchArgument(
            "sim_time_offset_s",
            default_value="0.0",
            description="Initial time offset (s) when use_sim_time_offset is true",
        ),
        DeclareLaunchArgument(
            "time_scale",
            default_value="1.0",
            description="Simulation time multiplier when use_sim_time_offset is true",
        ),
        DeclareLaunchArgument(
            "enable_vision",
            default_value="false",
            description="Include sat_vision obstruction detection launch",
        ),
        DeclareLaunchArgument(
            "start_camera",
            default_value="false",
            description="Launch realsense2_camera from sat_vision (when enable_vision:=true)",
        ),
        DeclareLaunchArgument(
            "require_tracking",
            default_value="true",
            description="Only confirm obstructions while pointing controller is TRACKING",
        ),
        DeclareLaunchArgument(
            "vision_params_file",
            default_value=vision_params_default,
            description="Path to sat_vision YAML parameter file",
        ),
    ]

    ur_control_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("ur_robot_driver"), "launch", "ur_control.launch.py"]
            )
        ),
        condition=IfCondition(LaunchConfiguration("start_ur_driver")),
        launch_arguments={
            "ur_type": LaunchConfiguration("ur_type"),
            "robot_ip": LaunchConfiguration("robot_ip"),
            "use_fake_hardware": LaunchConfiguration("use_mock_hardware"),
            "fake_sensor_commands": LaunchConfiguration("use_mock_hardware"),
            "use_mock_hardware": LaunchConfiguration("use_mock_hardware"),
            "launch_rviz": LaunchConfiguration("launch_rviz"),
            "initial_joint_controller": "scaled_joint_trajectory_controller",
        }.items(),
    )

    ephemeris_node = Node(
        package="sat_tracker",
        executable="ephemeris_manager_node",
        name="ephemeris_manager_node",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "offline_only": ParameterValue(
                    LaunchConfiguration("offline_only"), value_type=bool
                ),
                "use_sim_time_offset": ParameterValue(
                    LaunchConfiguration("use_sim_time_offset"), value_type=bool
                ),
                "sim_time_offset_s": ParameterValue(
                    LaunchConfiguration("sim_time_offset_s"), value_type=float
                ),
                "time_scale": ParameterValue(
                    LaunchConfiguration("time_scale"), value_type=float
                ),
            },
        ],
    )

    pointing_node = Node(
        package="sat_tracker",
        executable="pointing_controller_node",
        name="pointing_controller_node",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "dry_run_io": ParameterValue(
                    LaunchConfiguration("dry_run_io"), value_type=bool
                ),
            },
        ],
    )

    sat_vision_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("sat_vision"), "launch", "sat_vision.launch.py"]
            )
        ),
        condition=IfCondition(LaunchConfiguration("enable_vision")),
        launch_arguments={
            "params_file": LaunchConfiguration("vision_params_file"),
            "start_camera": LaunchConfiguration("start_camera"),
            "require_tracking": LaunchConfiguration("require_tracking"),
        }.items(),
    )

    return LaunchDescription(
        [*declare_args, ur_control_launch, ephemeris_node, pointing_node, sat_vision_launch]
    )
