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


def test_body_tracking_launch_uses_combined_in_process_pipeline():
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
    assert inline_params["publish_debug_images"] == "$(var debug)"
    assert "publish_images" not in inline_params


def test_continuity_and_apriltag_defaults_in_yaml():
    params = _load_ros_params(BODY_TRACKING_CONFIG_PATH)

    expected_defaults = {
        "camera_resolution": "HD1080",
        "camera_fps": 30,
        "fusion_publish_rate_hz": 20.0,
        "fusion_diagnostics_rate_hz": 1.0,
        "body_model": "HUMAN_BODY_ACCURATE",
        "body_format": "BODY_18",
        "confidence_threshold": 65.0,
        "overlay_min_confidence": 65.0,
        "single_body_switch_frames": 30,
        "single_body_logical_id": 0,
        "single_body_bridge_timeout_sec": 0.5,
        "single_body_bridge_max_speed_mps": 2.0,
        "camera_body_fallback_enabled": True,
        "camera_body_fallback_minimum_cameras": 2,
        "camera_body_fallback_consensus_distance_m": 0.5,
        "fused_body_max_jump_m": 0.5,
        "body_prediction_timeout_sec": 1.0,
        "depth_mode": "NEURAL",
        "fusion_skeleton_smoothing": 0.1,
        "fusion_minimum_allowed_cameras": 1,
        "fusion_minimum_allowed_keypoints": 7,
        "sender_tracking_enabled": True,
        "fusion_tracking_enabled": True,
        "body_fitting_enabled": True,
        "max_detection_rate_hz": 20.0,
        "use_depth": True,
        "depth_inner_margin_ratio": 0.20,
        "depth_min_valid_samples": 25,
        "depth_min_valid_fraction": 0.25,
        "depth_plane_inlier_threshold_m": 0.015,
        "depth_plane_max_rmse_m": 0.010,
        "depth_max_pnp_translation_delta_m": 0.20,
        "depth_max_pnp_rotation_delta_deg": 20.0,
        "depth_max_size_error_fraction": 0.25,
        "pnp_ambiguity_reprojection_margin_px": 0.25,
        "pnp_prior_max_age_sec": 0.25,
        "learn_tag_transform": True,
        "tag_transform_bootstrap_duration_sec": 2.5,
        "tag_transform_bootstrap_min_samples": 30,
        "tag_transform_pair_max_age_sec": 0.10,
        "tag_transform_bootstrap_translation_outlier_m": 0.03,
        "tag_transform_bootstrap_rotation_outlier_deg": 8.0,
        "tag_transform_online_alpha": 0.01,
        "tag_transform_max_translation_step_m": 0.002,
        "tag_transform_max_rotation_step_deg": 0.25,
        "tag_pair_baseline_orientation_weight": 0.0,
        "fixed_tag_frame_z_m": 1.0,
        "kalman_position_measurement_std_m": 0.010,
        "kalman_yaw_measurement_std_deg": 1.5,
        "kalman_linear_acceleration_std_mps2": 1.0,
        "kalman_yaw_acceleration_std_degps2": 90.0,
        "kalman_initial_linear_velocity_std_mps": 1.0,
        "kalman_initial_yaw_rate_std_degps": 90.0,
        "kalman_reset_sec": 0.5,
        "initial_tag_frame_offset_m": 0.03,
        "learn_tag_separation": True,
        "tag_separation_ema_alpha": 0.05,
        "tag_separation_max_innovation_m": 0.02,
    }

    assert {name: params.get(name) for name in expected_defaults} == expected_defaults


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
    assert zed_params["enable_apriltag_fusion"] is False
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

    camera_includes = launch.findall("include")
    assert len(camera_includes) == 3
    for include in camera_includes:
        args = {
            arg.attrib["name"]: arg.attrib.get("value")
            for arg in include.findall("arg")
        }
        assert (
            args["ros_params_override_path"]
            == "$(find-pkg-share zed_launcher)/config/server.yaml"
        )

    common = _load_ros_params(SERVER_CONFIG_PATH, "/**")
    assert common["general"]["grab_resolution"] == "HD1080"
    assert common["general"]["grab_frame_rate"] == 30
    assert common["stream_server"]["target_framerate"] == 30
    assert common["stream_server"]["stream_enabled"] is True
    assert common["depth"]["depth_mode"] == "NONE"

    assert _load_ros_params(SERVER_CONFIG_PATH, "/zed_left/zed_node")["stream_server"]["port"] == 30000
    assert _load_ros_params(SERVER_CONFIG_PATH, "/zed_center/zed_node")["stream_server"]["port"] == 30004
    assert _load_ros_params(SERVER_CONFIG_PATH, "/zed_right/zed_node")["stream_server"]["port"] == 30002


def test_rviz_exposes_only_three_combined_camera_overlays():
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
    assert "/rgb/color/rect/skeleton_overlay" not in config
    assert "/rgb/color/rect/apriltag_overlay" not in config
    assert "/rgb/color/rect/image" not in config
