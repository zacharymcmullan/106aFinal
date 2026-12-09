"""Launch the sat_vision pipeline: static TF, cloud detector, depth processor, obstruction checker.

Optionally starts the RealSense driver with depth aligned to color.
Run sat_tracker's launch file separately (it provides /pointing_controller/state,
/sat_tracker/obstruct_target, and, through the UR driver, the base_link -> tool0 TF).
"""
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
        [FindPackageShare("sat_vision"), "config", "vision_params.yaml"]
    )
    params = LaunchConfiguration("params_file")

    declare_args = [
        DeclareLaunchArgument(
            "params_file", default_value=params_default,
            description="Path to the sat_vision YAML parameter file"),
        DeclareLaunchArgument(
            "start_camera", default_value="false",
            description="Also start realsense2_camera (rs_launch.py) with aligned depth"),
        DeclareLaunchArgument(
            "require_tracking", default_value="true",
            description="Only trigger while /pointing_controller/state is TRACKING"),
    ]

    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("realsense2_camera"), "launch", "rs_launch.py"])
        ),
        condition=IfCondition(LaunchConfiguration("start_camera")),
        launch_arguments={"align_depth.enable": "true"}.items(),
    )

    def node(executable, name, extra=None):
        return Node(
            package="sat_vision",
            executable=executable,
            name=name,
            output="screen",
            parameters=[params] + ([extra] if extra else []),
        )

    return LaunchDescription([
        *declare_args,
        camera,
        node("static_tf", "static_tf_node"),
        node("cloud_detector", "cloud_detector_node"),
        node("depth_processor", "depth_processor_node"),
        node("obstruction_checker", "obstruction_checker_node", {
            "require_tracking": ParameterValue(
                LaunchConfiguration("require_tracking"), value_type=bool),
        }),
    ])
