from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tlc.constants import CONFIDENCE, IMAGE_HEIGHT, IMAGE_WIDTH, INSTANCE_PROPERTIES, LABEL, RLES
from tlc.data_types import SegmentationMasks
from tlc.helpers import SegmentationHelper
from tlc.schemas import ConfidenceSchema
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils import LOGGER, ops

from tlc_ultralytics.constants import (
    IMAGE_COLUMN_NAME,
    PREDICTED_SEGMENTATIONS,
    TLC_COLORSTR,
)
from tlc_ultralytics.detect.validator import TLCDetectionValidator
from tlc_ultralytics.engine.validator import PREDICTION_INDEX
from tlc_ultralytics.segment.utils import nondeterministic_algorithms, rles_from_column_major_masks
from tlc_ultralytics.utils.dataset import check_tlc_dataset

if TYPE_CHECKING:
    import tlc


class TLCSegmentationValidator(TLCDetectionValidator, SegmentationValidator):
    _default_image_column_name = IMAGE_COLUMN_NAME

    _mask_chunk_instances = 32
    """Upper bound on how many instances have their masks upsampled at a time in `_rles_at_original_resolution`.

    Keep this below 50: on CPU, `ops.crop_mask` switches at `n < 50` from exact float box comparisons to a loop over
    rounded integer box coordinates, so a chunk size at or above 50 would make chunked and unchunked mask generation
    differ by up to a boundary pixel for the chunks that reach it. Below the threshold every chunk takes the same
    (rounding) branch, so the chunking itself does not change the result.
    """

    _mask_chunk_pixels = 64 * 1024 * 1024
    """Pixel budget per mask chunk, bounding the float32 transient of the upsampling to ~256 MB.

    Chunks are sized from the original image area, so a chunk stays within this budget on large images (a 4K image
    gives 8 instances per chunk) and is capped by `_mask_chunk_instances` on small ones. Each chunk is RLE-encoded
    as soon as it is built, so this also bounds the dense masks held in host memory to one chunk.
    """

    _mask_sources: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    """The current batch's per-image `(prototypes, mask coefficients)`, stashed by `postprocess`."""

    _mask_imgsz: list[int] | None = None
    """The current batch's model-input mask size, derived from the prototype resolution as Ultralytics does."""

    def check_dataset(self, *args, **kwargs):
        return check_tlc_dataset(*args, task="segment", settings=self._settings, **kwargs)

    def postprocess(self, preds: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:  # ty: ignore[incompatible-method-override]
        """Post-process predictions, mirroring `SegmentationValidator.postprocess`.

        Each image's prototypes and mask coefficients are stashed on the way, so `_scale_filtered_pred` can build
        full-resolution masks for the filtered predictions only.
        """
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]

        # `DetectionValidator.postprocess` is called explicitly rather than through `super()`: the next
        # `postprocess` in the MRO is `SegmentationValidator`'s, which is exactly the mask handling being replaced
        # below.
        self._stash_raw_preds(preds)
        outputs = DetectionValidator.postprocess(self, preds[0])

        process = self.process
        if process is None:
            raise RuntimeError(
                "No mask processing function is set. `init_metrics` selects one and always runs before the first "
                "batch is post-processed."
            )

        imgsz = [4 * x for x in proto.shape[2:]]  # get image size from proto
        self._mask_imgsz = imgsz
        self._mask_sources = []
        for i, pred in enumerate(outputs):
            coefficient = pred.pop("extra")
            self._mask_sources.append((proto[i], coefficient))
            pred["masks"] = (
                process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
                if coefficient.shape[0]
                else torch.zeros(
                    (0, *(imgsz if process is ops.process_mask_native else proto.shape[2:])),
                    dtype=torch.uint8,
                    device=pred["bboxes"].device,
                )
            )
        return outputs

    def _scale_filtered_pred(self, i, filtered, pbatch):
        """Scale image `i`'s filtered predictions and RLE-encode their masks at the original image resolution."""
        proto, coefficients = self._mask_sources[i]  # ty: ignore[not-subscriptable]

        # `DetectionValidator.scale_preds` scales the boxes only; `SegmentationValidator`'s would scale the
        # quarter-resolution masks being replaced here.
        scaled = DetectionValidator.scale_preds(self, filtered, pbatch)
        scaled["rles"] = self._rles_at_original_resolution(
            proto,
            coefficients[filtered[PREDICTION_INDEX]],
            filtered["bboxes"],  # model-input coords, as `crop_mask` expects; `scaled["bboxes"]` are not
            pbatch,
        )  # ty: ignore[invalid-assignment]
        return scaled

    def _rles_at_original_resolution(
        self,
        proto: torch.Tensor,
        coefficients: torch.Tensor,
        bboxes: torch.Tensor,
        pbatch: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """RLE-encode one image's filtered instance masks at its original resolution, one COCO RLE per instance.

        Masks are built and encoded a chunk at a time (see `_mask_chunk_pixels`), so neither the float32 upsampling
        transient nor the dense uint8 masks ever exceed one chunk: no full-resolution mask stack exists for the
        image, let alone the batch. The intermediate `ops.process_mask_native` builds at `_mask_imgsz`, which is
        smaller than `ori_shape` whenever the image was downscaled to the model input, so sizing the chunk from
        `ori_shape` bounds both steps.

        Each chunk is transposed on the device to `(n, W, H)`, column-major per mask, the order RLE counts runs in.
        On CUDA the runs are found on the GPU (`rles_from_column_major_masks`), so only run boundaries leave the
        device. On any other device the chunk is copied to host memory (a no-op for CPU, and required for e.g. MPS,
        which pycocotools cannot read from directly) and its `(H, W, n)` view is the Fortran-ordered layout
        pycocotools encodes from, so `SegmentationHelper.rles_from_masks` reads it without a copy. Both paths give
        the same RLEs.

        The masks are upsampled with PyTorch's deterministic algorithms turned off (see `nondeterministic_algorithms`),
        which is several times faster on CUDA during training and gives the same masks.
        """
        h, w = (int(x) for x in pbatch["ori_shape"])
        num_instances = coefficients.shape[0]
        rles: list[dict[str, Any]] = []

        chunk_size = max(1, min(self._mask_chunk_instances, self._mask_chunk_pixels // max(1, h * w)))
        for start in range(0, num_instances, chunk_size):
            stop = min(start + chunk_size, num_instances)
            with nondeterministic_algorithms():
                native = ops.process_mask_native(
                    proto, coefficients[start:stop], bboxes[start:stop], shape=self._mask_imgsz
                )
                scaled = ops.scale_masks(native[None], (h, w), ratio_pad=pbatch["ratio_pad"])[0]
            chunk = scaled.byte().transpose(1, 2).contiguous()  # (n, W, H)
            del native, scaled
            if chunk.is_cuda:
                rles.extend(rles_from_column_major_masks(chunk, h, w))
            else:
                rles.extend(SegmentationHelper.rles_from_masks(chunk.cpu().numpy().transpose(2, 1, 0)))  # ty: ignore[invalid-argument-type]
            del chunk

        return rles

    def _get_metrics_schemas(self) -> dict[str, tlc.Schema]:
        instance_properties_structure = {
            CONFIDENCE: ConfidenceSchema(writable=False),
        }

        segment_schema = SegmentationMasks.schema(
            classes=self.data["names_3lc"],  # ty: ignore[not-subscriptable]
            per_instance_schemas=instance_properties_structure,  # ty: ignore[invalid-argument-type]
            writable=False,
        )

        # Instance-embedding columns are added by the mixin (raw during streaming,
        # reduced during the end-of-pass rewrite).
        return {PREDICTED_SEGMENTATIONS: segment_schema}

    def _compute_3lc_metrics(self, preds, batch):
        annotations = self._process_predictions(preds, batch)

        # Every image in the batch has consumed its stash by now, so release the prototypes and coefficients.
        self._mask_sources = None
        self._mask_imgsz = None

        return {PREDICTED_SEGMENTATIONS: annotations}

    def _prepare_loss_fn(self, model):
        if self._settings.collect_loss:
            LOGGER.warning(
                f"{TLC_COLORSTR}Per-sample loss collection is not supported for the 'segment' task. "
                "Disabling loss collection for this run."
            )
            self._settings.collect_loss = False

    def _build_annotation(self, scaled, mapped_classes, h, w):
        """Return the annotation in the metrics column's row form, with the masks already RLE-encoded.

        This is exactly what the column's `SegmentationMasks` sample type turns a `SegmentationMasks` into when the
        metrics writer stores it. The writer passes values its sample type does not claim through unchanged, so
        handing it the row form lets `_rles_at_original_resolution` encode masks as they are built, instead of
        every image of the batch holding its dense masks until the batch is written.
        """
        return {
            IMAGE_HEIGHT: h,
            IMAGE_WIDTH: w,
            INSTANCE_PROPERTIES: {LABEL: list(mapped_classes), CONFIDENCE: scaled["conf"].tolist()},
            RLES: [rle["counts"] for rle in scaled["rles"]],
        }

    def _empty_annotation(self, h, w):
        """Return an annotation without instances, in the same row form as `_build_annotation`.

        The metrics writer requires the first value of every batch in a column to have the same type, so an image
        without predictions must not hand it a `SegmentationMasks` while one with predictions hands it a row.
        """
        return SegmentationMasks.create_empty(image_height=h, image_width=w).to_row()

    # Instance embeddings pool the feature map with the predicted/GT segmentation masks.
    _instance_geometry_kind = "mask"

    def _instance_regions(self, source, h: int, w: int, device) -> torch.Tensor:
        """Return one image's predicted or ground-truth masks for instance-embedding pooling.

        Both come at the prototype resolution (`imgsz // 4`): predicted masks from Ultralytics' `postprocess`,
        ground-truth masks from its `_prepare_batch`. The pooling resizes them to the feature-map resolution, so
        `h` and `w` are unused here — a mask resolution is neither claimed nor required.
        """
        masks = source.get("masks") if source is not None else None
        if masks is None or masks.numel() == 0:
            return torch.empty((0, 0, 0), device=device)
        return masks.to(device)
