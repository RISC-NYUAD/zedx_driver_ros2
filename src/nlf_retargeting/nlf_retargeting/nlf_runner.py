"""Self-contained TorchScript NLF (+ built-in smplfitter) GPU inference runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

DEFAULT_MODEL_PATH = "/opt/nlf/models/nlf_l_multi_0.3.2.patch6.torchscript"


@dataclass
class NlfDetectionResult:
    boxes: np.ndarray        # (M, 5): x, y, w, h, conf
    poses: np.ndarray        # (M, 72) or (M, 24, 3): SMPL axis-angle pose
    joints3d: np.ndarray     # (M, 24, 3): SMPL 3D joints in camera optical frame (mm)


class NlfRunner:
    """Runs NLF TorchScript detect_smpl_batched on CUDA with known camera intrinsics."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = "cuda",
        model_name: str = "smpl",
        num_aug: int = 1,
        max_detections: int = 3,
        detector_threshold: float = 0.3,
        use_fp16: bool = False,
    ) -> None:
        import torch
        import torchvision  # noqa: F401  # Required by NLF TorchScript ops.

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"NLF TorchScript model not found at '{model_path}'. "
                "Rebuild the Docker image or download nlf_l_multi_0.3.2.patch6.torchscript."
            )

        self._torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.num_aug = int(num_aug)
        self.max_detections = int(max_detections)
        self.detector_threshold = float(detector_threshold)
        self.use_fp16 = bool(use_fp16) and self.device.type == "cuda"

        self._model = torch.jit.load(model_path, map_location=self.device).eval()

        # Inspect supported kwargs on detect_smpl_batched once so we never pass
        # an unsupported argument across NLF TorchScript patch versions.
        schema_str = str(self._model.detect_smpl_batched.schema)
        self._supported_kwargs = set()
        for kw in (
            "intrinsic_matrix",
            "model_name",
            "num_aug",
            "max_detections",
            "detector_threshold",
            "internal_batch_size",
        ):
            if f"{kw}=" in schema_str or f" {kw}:" in schema_str or f" {kw}=" in schema_str:
                self._supported_kwargs.add(kw)

    def warmup(self, height: int = 540, width: int = 960) -> None:
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        self.infer(dummy, intrinsic_matrix=None)

    def infer(
        self,
        rgb_hwc_uint8: np.ndarray,
        intrinsic_matrix: Optional[np.ndarray] = None,
    ) -> NlfDetectionResult:
        """Run single-frame NLF + smplfitter inference on an RGB HxWx3 uint8 image."""
        torch = self._torch
        frame = (
            torch.from_numpy(np.ascontiguousarray(rgb_hwc_uint8))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )

        kwargs = {}
        if "model_name" in self._supported_kwargs:
            kwargs["model_name"] = self.model_name
        if "num_aug" in self._supported_kwargs:
            kwargs["num_aug"] = self.num_aug
        if "max_detections" in self._supported_kwargs:
            kwargs["max_detections"] = self.max_detections
        if "detector_threshold" in self._supported_kwargs:
            kwargs["detector_threshold"] = self.detector_threshold
        if intrinsic_matrix is not None and "intrinsic_matrix" in self._supported_kwargs:
            k_mat = np.asarray(intrinsic_matrix, dtype=np.float32).reshape(1, 3, 3)
            kwargs["intrinsic_matrix"] = torch.from_numpy(k_mat).to(self.device)

        with torch.inference_mode():
            if self.use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = self._model.detect_smpl_batched(frame, **kwargs)
            else:
                pred = self._model.detect_smpl_batched(frame, **kwargs)

        boxes_t = pred["boxes"][0] if "boxes" in pred else None
        poses_t = pred["pose"][0]
        joints_t = pred["joints3d"][0]

        n_det = int(poses_t.shape[0])
        if n_det == 0:
            return NlfDetectionResult(
                boxes=np.zeros((0, 5), dtype=np.float64),
                poses=np.zeros((0, 72), dtype=np.float64),
                joints3d=np.zeros((0, 24, 3), dtype=np.float64),
            )

        poses_np = poses_t.detach().float().cpu().numpy().astype(np.float64)
        joints_np = joints_t.detach().float().cpu().numpy().astype(np.float64)
        if boxes_t is not None and len(boxes_t) == n_det:
            boxes_np = boxes_t.detach().float().cpu().numpy().astype(np.float64)
        else:
            boxes_np = np.ones((n_det, 5), dtype=np.float64)
        return NlfDetectionResult(boxes=boxes_np, poses=poses_np, joints3d=joints_np)
