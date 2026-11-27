import json
import os
from pathlib import Path
from typing import NamedTuple


class CameraSelection(NamedTuple):
    camera_id: int
    name: str
    serial_number: int
    stream_port: int


_CAMERA_NAMES = ("zed_left", "zed_center", "zed_right")
_STREAM_PORTS = (30000, 30004, 30002)
_FUSED_OVERLAY_TOPIC = (
    "/zed_fusion/zed_node/rgb/color/rect/body_tracking_overlay"
)


def load_camera_selection(calibration_path, camera_id):
    try:
        selected_id = int(camera_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("camera_id must be one of 0, 1, or 2") from exc

    if str(camera_id).strip() != str(selected_id) or selected_id not in range(3):
        raise ValueError("camera_id must be one of 0, 1, or 2")

    path = Path(calibration_path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read Fusion calibration '{path}': {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Fusion calibration '{path}' is not valid JSON: {exc}"
        ) from exc

    if not isinstance(document, dict) or len(document) != 3:
        raise RuntimeError(
            "Fusion calibration must contain exactly three ordered cameras"
        )

    ordered_serials = []
    seen_serials = set()
    for calibration_id, (calibration_key, entry) in enumerate(document.items()):
        try:
            fusion_configuration = entry["FusionConfiguration"]
            serial_number = fusion_configuration["serial_number"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Calibration camera {calibration_id} is missing "
                "FusionConfiguration.serial_number"
            ) from exc

        if (
            isinstance(serial_number, bool)
            or not isinstance(serial_number, int)
            or serial_number <= 0
        ):
            raise RuntimeError(
                f"Calibration camera {calibration_id} has an invalid serial "
                "number"
            )

        try:
            key_serial = int(calibration_key)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Calibration camera {calibration_id} has a non-serial "
                "object key"
            ) from exc
        if key_serial != serial_number:
            raise RuntimeError(
                f"Calibration camera {calibration_id} key {calibration_key} "
                f"does not match serial {serial_number}"
            )
        if serial_number in seen_serials:
            raise RuntimeError(
                f"Fusion calibration contains duplicate serial {serial_number}"
            )
        seen_serials.add(serial_number)
        ordered_serials.append(serial_number)

    return CameraSelection(
        camera_id=selected_id,
        name=_CAMERA_NAMES[selected_id],
        serial_number=ordered_serials[selected_id],
        stream_port=_STREAM_PORTS[selected_id],
    )


def _launch_nodes(context):
    from ament_index_python.packages import get_package_share_directory
    from launch.actions import GroupAction
    from launch.conditions import IfCondition
    from launch.substitutions import LaunchConfiguration
    from launch_ros.actions import Node, SetRemap

    package_share = Path(get_package_share_directory("zed_launcher"))
    calibration_path = package_share / "calibration" / "zedx" / "calibration.json"
    base_params = package_share / "config" / "body_tracking.yaml"
    single_params = package_share / "config" / "body_tracking_single_camera.yaml"
    rviz_path = package_share / "rviz" / "body_fusion_single_camera.rviz"

    selection = load_camera_selection(
        calibration_path, LaunchConfiguration("camera_id").perform(context)
    )
    debug = LaunchConfiguration("debug").perform(context).strip().lower() in (
        "true",
        "1",
    )
    physical_overlay_topic = (
        f"/{selection.name}/zed_node/rgb/color/rect/body_tracking_overlay"
    )

    return [
        GroupAction(
            scoped=True,
            actions=[
                SetRemap(
                    src=physical_overlay_topic,
                    dst=_FUSED_OVERLAY_TOPIC,
                ),
                Node(
                    package="zed_launcher",
                    executable="body_tracking_node",
                    output="screen",
                    parameters=[
                        str(base_params),
                        str(single_params),
                        {
                            "stream_address": os.environ.get(
                                "ZED_BOX_IP", "127.0.0.1"
                            ),
                            "fusion_config_path": str(calibration_path),
                            "camera_names": [selection.name],
                            "camera_serials": [selection.serial_number],
                            "stream_ports": [selection.stream_port],
                            "publish_overlay_images": debug,
                            "publish_debug_images": debug,
                        },
                    ],
                ),
            ],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration("rviz")),
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", str(rviz_path)],
        ),
    ]


def generate_launch_description():
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    return LaunchDescription(
        [
            DeclareLaunchArgument("camera_id", default_value="0"),
            DeclareLaunchArgument("debug", default_value="false"),
            DeclareLaunchArgument("rviz", default_value="false"),
            OpaqueFunction(function=_launch_nodes),
        ]
    )
