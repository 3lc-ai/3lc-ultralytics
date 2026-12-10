from __future__ import annotations

from typing import Any

import numpy as np
import tlc

from tlc_ultralytics.constants import IMAGE_COLUMN_NAME, POSE_LABEL_COLUMN_NAME
from tlc_ultralytics.detect.dataset import BaseTLCYOLODataset
from tlc_ultralytics.utils.dataset import map_label


class TLCYOLOPoseDataset(BaseTLCYOLODataset):
    """3LC YOLO dataset for pose (keypoints) models.

    Builds YOLO-compatible per-image labels dict with keys: im_file, shape, cls, bboxes, keypoints.
    """

    def __init__(
        self,
        table,
        data=None,
        exclude_zero=False,
        class_map=None,
        image_column_name=None,
        label_column_name=None,
        **kwargs,
    ):
        super().__init__(
            table,
            data=data,
            exclude_zero=exclude_zero,
            class_map=class_map,
            image_column_name=image_column_name or IMAGE_COLUMN_NAME,
            label_column_name=label_column_name or POSE_LABEL_COLUMN_NAME,
            **kwargs,
        )
        self._post_init()

    def _get_label_from_row(self, im_file: str, row: Any, example_id: int) -> dict[str, Any]:
        pose_root = self._label_column_name.split(".")[0]  # ty: ignore[missing-union-attribute]
        label_column_value = row[pose_root]

        # Desired fixed K from dataset config (default 17) for empty-case shapes
        kpt_shape = self.data.get("kpt_shape")
        instances = tlc.data_types.Keypoints2D.from_row(label_column_value)

        # Image dimensions and raw arrays. The coordinate-space bounds carry the image
        # dimensions; fall back to the real image size if they are missing or non-positive.
        image_height = float(instances.y_max - (instances.y_min or 0)) if instances.y_max else 0.0
        image_width = float(instances.x_max - (instances.x_min or 0)) if instances.x_max else 0.0
        image_height, image_width = self._resolve_image_dimensions(im_file, image_height, image_width)
        # Unlabeled rows come back with `labels=None`
        labels = instances.labels if instances.labels is not None else np.zeros(0, dtype=np.int32)
        labels = labels.astype(np.int32, copy=False)  # (N,)
        bboxes_xyxy = instances.bounding_boxes.astype(np.float32, copy=False)  # (N,4) [x_min, y_min, x_max, y_max]
        kxy = instances.keypoints.astype(np.float32, copy=False)  # (N,K,2)
        vis = instances.keypoint_visibilities  # (N,K) ndarray; empty (0, 0) when no visibilities

        # Normalize keypoints to [0,1]
        kxy[..., 0] /= image_width
        kxy[..., 1] /= image_height

        # Vectorized: xyxy (abs) -> center-xywh (normalized)
        xy_min = bboxes_xyxy[:, 0:2]
        xy_max = bboxes_xyxy[:, 2:4]
        wh_abs = xy_max - xy_min
        ctr_abs = xy_min + 0.5 * wh_abs
        scale = np.array([image_width, image_height], dtype=np.float32)
        bboxes_arr = np.concatenate([(ctr_abs / scale), (wh_abs / scale)], axis=1).astype(np.float32)

        # Handle empty vs non-empty
        if labels.size == 0:
            K_cfg = int(kpt_shape[0]) if kpt_shape else (int(kxy.shape[1]) if kxy.shape[1] > 0 else 17)
            cls_arr = np.zeros((0, 1), dtype=np.float32)
            bboxes_arr = np.zeros((0, 4), dtype=np.float32)
            kp_stack = np.zeros((0, K_cfg, 3), dtype=np.float32)
        else:
            mapped_list = [
                map_label(self._class_map, v, self.table, self._label_column_name, "pose", example_id)  # ty: ignore[invalid-argument-type]
                for v in labels.tolist()
            ]
            cls_arr = np.asarray(mapped_list, dtype=np.float32).reshape(-1, 1)

            # Build (N,K,3) with visibilities (empty default → assume all visible).
            if vis.size == 0:
                vis_arr = np.ones((kxy.shape[0], kxy.shape[1], 1), dtype=np.float32)
            else:
                vis_arr = vis.astype(np.float32, copy=False).reshape(kxy.shape[0], kxy.shape[1], 1)
            kp_stack = np.concatenate([kxy, vis_arr], axis=2)

        return {
            "im_file": im_file,
            "shape": (round(image_height), round(image_width)),
            "cls": cls_arr,
            "bboxes": bboxes_arr,
            "segments": [],
            "keypoints": kp_stack,  # (N, K, 3)
            "normalized": True,
            "bbox_format": "xywh",
            "example_id": example_id,
        }
