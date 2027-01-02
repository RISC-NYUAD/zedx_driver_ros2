from pathlib import Path
import re
import xml.etree.ElementTree as ET
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_PATH = PACKAGE_ROOT / "launch" / "body_tracking.launch.xml"
ZED_LAUNCH_PATH = PACKAGE_ROOT / "launch" / "zed.launch.xml"
SERVER_LAUNCH_PATH = PACKAGE_ROOT / "launch" / "server.launch.xml"
BODY_TRACKING_CONFIG_PATH = PACKAGE_ROOT / "config" / "body_tracking.yaml"
ZED_CONFIG_PATH = PACKAGE_ROOT / "config" / "zed.yaml"
SERVER_CONFIG_PATH = PACKAGE_ROOT / "config" / "server.yaml"
RVIZ_PATH = PACKAGE_ROOT / "rviz" / "body_fusion.rviz"


def _load_ros_params(path: Path, node_key: str = "/**") -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data[node_key]["ros__parameters"]


def test_body_tracking_launch_uses_body_tracking_node():
    launch = ET.parse(LAUNCH_PATH).getroot()
    executables = [node.attrib.get("exec") for node in launch.findall("node")]

    assert executables.count("body_tracking_node") == 1
    assert "zed_body_fusion_node" not in executables
    assert "apriltag_fusion_node" not in executables

    argument_names = {arg.attrib.get("name") for arg in launch.findall("arg")}
    assert argument_names == {"debug", "rviz"}

    body_tracking_node = next(
        node
        for node in launch.findall("node")
        if node.attrib.get("exec") == "body_tracking_node"
    )
    param_files = [
        param.attrib.get("from")
        for param in body_tracking_node.findall("param")
        if "from" in param.attrib
    ]
    assert param_files == [
        "$(find-pkg-share zed_launcher)/config/body_tracking.yaml"
    ]

    inline_params = {
        param.attrib["name"]: param.attrib.get("value")
        for param in body_tracking_node.findall("param")
        if "name" in param.attrib
    }
    assert inline_params["publish_overlay_images"] == "$(var debug)"
    assert inline_params["publish_per_camera_skeletons"] == "$(var debug)"
    assert "publish_debug_images" not in inline_params
    assert "publish_images" not in inline_params


def test_body_tracking_defaults_in_yaml():
    params = _load_ros_params(BODY_TRACKING_CONFIG_PATH)

    expected_defaults = {
        "camera_resolution": "HD1080",
        "camera_fps": 30,
        "fusion_publish_rate_hz": 30.0,
        "fusion_diagnostics_rate_hz": 1.0,
        "body_model": "HUMAN_BODY_MEDIUM",
        "body_format": "BODY_18",
        "image_publish_rate_hz": 30.0,
        "image_jpeg_quality": 85,
        "confidence_threshold": 70.0,
        "overlay_min_confidence": 70.0,
        "single_body_switch_frames": 30,
        "single_body_logical_id": 0,
        "single_body_bridge_timeout_sec": 0.5,
        "single_body_bridge_max_speed_mps": 2.0,
        "camera_body_fallback_enabled": True,
        "camera_body_fallback_minimum_cameras": 2,
        "camera_body_fallback_consensus_distance_m": 0.5,
        "fused_body_max_jump_m": 0.5,
        "robot_pelvis_frame": "pelvis",
        "robot_exclusion_radius_m": 0.35,
        "robot_tf_timeout_sec": 1.0,
        "body_prediction_timeout_sec": 1.0,
        "depth_mode": "NEURAL",
        "output_poses_topic": "body_trk/skeleton_poses",
        "fusion_skeleton_smoothing": 0.15,
        "fusion_minimum_allowed_cameras": 1,
        "fusion_minimum_allowed_keypoints": 7,
        "sender_tracking_enabled": True,
        "fusion_tracking_enabled": True,
        "body_fitting_enabled": False,
    }

    assert {name: params.get(name) for name in expected_defaults} == expected_defaults
    assert not any("apriltag" in key or "tag_" in key for key in params)


def test_zed_launch_and_yaml_overrides():
    launch = ET.parse(ZED_LAUNCH_PATH).getroot()
    argument_names = {arg.attrib.get("name") for arg in launch.findall("arg")}
    assert argument_names == {"debug", "rviz"}

    group = launch.find("group")
    assert group is not None
    remap = group.find("set_remap")
    assert remap is not None
    assert (
        remap.attrib.get("from")
        == "/zed/zed_node/rgb/color/rect/body_tracking_overlay"
    )
    assert (
        remap.attrib.get("to")
        == "/zed_fusion/zed_node/rgb/color/rect/body_tracking_overlay"
    )

    body_tracking_node = group.find("node")
    assert body_tracking_node is not None
    param_files = [
        param.attrib.get("from")
        for param in body_tracking_node.findall("param")
        if "from" in param.attrib
    ]
    assert param_files == [
        "$(find-pkg-share zed_launcher)/config/body_tracking.yaml",
        "$(find-pkg-share zed_launcher)/config/zed.yaml",
    ]

    zed_params = _load_ros_params(ZED_CONFIG_PATH)
    assert zed_params["input_mode"] == "live"
    assert "enable_apriltag_fusion" not in zed_params
    assert zed_params["fusion_config_path"] == ""
    assert zed_params["camera_names"] == ["zed"]
    assert zed_params["camera_serials"] == [0]
    assert zed_params["camera_resolution"] == "HD720"
    assert zed_params["camera_fps"] == 60
    assert zed_params["fusion_publish_rate_hz"] == 60.0
    assert zed_params["body_format"] == "BODY_38"
    assert zed_params["depth_mode"] == "NEURAL_PLUS"
    assert zed_params["single_body_bridge_max_speed_mps"] == 0.0


def test_server_stream_defaults_match_default_profile():
    launch = ET.parse(SERVER_LAUNCH_PATH).getroot()
    assert launch.findall("arg") == []

    # First camera starts immediately; cameras 2 and 3 are staggered via <timer>.
    assert len(launch.findall("include")) == 1
    timers = launch.findall("timer")
    assert [float(t.attrib["period"]) for t in timers] == [5.0, 10.0]

    camera_includes = list(launch.iter("include"))
    assert len(camera_includes) == 3
    ports_by_camera = {}
    for include in camera_includes:
        args = {
            arg.attrib["name"]: arg.attrib.get("value")
            for arg in include.findall("arg")
        }
        assert (
            args["ros_params_override_path"]
            == "$(find-pkg-share zed_launcher)/config/server.yaml"
        )
        ports_by_camera[args["camera_name"]] = args["param_overrides"]

    assert ports_by_camera == {
        "zed_left": "stream_server.port:=30000",
        "zed_center": "stream_server.port:=30004",
        "zed_right": "stream_server.port:=30002",
    }

    # Keep only /** in server.yaml; per-node stream_server sections shallow-overwrite
    # /**.stream_server in ROS 2 Humble ComposableNode loading and disable streaming.
    raw = yaml.safe_load(SERVER_CONFIG_PATH.read_text(encoding="utf-8"))
    assert list(raw.keys()) == ["/**"]
    common = raw["/**"]["ros__parameters"]
    assert common["general"]["grab_resolution"] == "HD1080"
    assert common["general"]["grab_frame_rate"] == 30
    assert common["stream_server"]["target_framerate"] == 30
    assert common["stream_server"]["stream_enabled"] is True
    assert common["stream_server"]["codec"] == "H264"
    assert common["stream_server"]["bitrate"] == 7000
    assert common["depth"]["depth_mode"] == "NONE"


def test_rviz_exposes_three_camera_overlays_and_frames():
    config = RVIZ_PATH.read_text(encoding="utf-8")
    expected_topics = {
        f"/zed_{camera}/zed_node/rgb/color/rect/body_tracking_overlay"
        for camera in ("left", "center", "right")
    }
    configured_topics = set(
        re.findall(
            r"Value: (/\S+/zed_node/rgb/color/rect/body_tracking_overlay)",
            config,
        )
    )

    assert configured_topics == expected_topics
    assert config.count("Class: rviz_default_plugins/Image") == 3
    for camera in ("left", "center", "right"):
        assert f"Reference Frame: zed_{camera}_left_camera_frame" in config
    assert "tag_frame" not in config
    assert "left_camera_optical_frame" not in config
    assert "/rgb/color/rect/skeleton_overlay" not in config
    assert "/rgb/color/rect/apriltag_overlay" not in config
    assert "/rgb/color/rect/image" not in config
