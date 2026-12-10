from __future__ import annotations

import json
from copy import copy
from functools import partial
from pathlib import Path
from typing import ClassVar

import numpy as np
import tlc
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.metrics import smooth

from tlc_ultralytics.constants import (
    DEFAULT_TRAIN_RUN_DESCRIPTION,
    TLC_COLORSTR,
)
from tlc_ultralytics.engine.utils import (
    _handle_deprecated_column_name,
    _restore_random_state,
)
from tlc_ultralytics.overrides import build_dataloader
from tlc_ultralytics.settings import Settings
from tlc_ultralytics.utils import create_sampler
from tlc_ultralytics.utils.dataset import check_tlc_dataset
from tlc_ultralytics.utils.generate_ddp import generate_ddp_command


class TLCTrainerMixin(BaseTrainer):
    """A class extending the BaseTrainer class for training Ultralytics YOLO models with 3LC,
    which implements common 3LC-specific behavior across tasks. Use as a Mixin class for task-specific
    trainers.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        LOGGER.info("Using 3LC Trainer 🌟")

        if RANK == -1:
            # Settings
            self._settings = overrides.pop("settings", Settings())  # ty: ignore[missing-union-attribute]

            self._settings.image_column_name = _handle_deprecated_column_name(
                overrides.pop("image_column_name", None),  # ty: ignore[missing-union-attribute]
                self._settings.image_column_name,
                self._default_image_column_name,  # ty: ignore[missing-attribute]
                column_name="image_column_name",
            )
            self._settings.label_column_name = _handle_deprecated_column_name(
                overrides.pop("label_column_name", None),  # ty: ignore[missing-union-attribute]
                self._settings.label_column_name,
                None,
                column_name="label_column_name",
            )

            self._settings.verify(training=True)

            # Tables / data
            if "data" not in overrides and "tables" not in overrides:  # ty: ignore[unsupported-operator]
                msg = "You must provide either `data` or `tables` to train with 3LC."
                raise ValueError(msg)

            if "data" in overrides and not isinstance(overrides["data"], (str, Path)):  # ty: ignore[not-subscriptable, unsupported-operator]
                msg = "`data` must be a string. If you are passing tables directly, use the `tables` argument instead."
                raise ValueError(msg)

            # Ensure tables is a dictionary of URLs to the table urls
            tables = overrides.pop("tables", None)  # ty: ignore[missing-union-attribute]
            if tables:
                self._tables = self._handle_tables_argument(tables)
            else:
                self._tables = None

        else:  # DDP worker nodes
            try:
                data = json.loads(overrides["data"])  # ty: ignore[not-subscriptable]
            except json.JSONDecodeError as e:
                msg = f"RANK {RANK} expected `data` to be a JSON string with run url, settings and tables."
                raise ValueError(msg) from e

            for key in ("run_url", "settings"):
                if key not in data:
                    msg = f"RANK {RANK} expected `data` to contain a `{key}` key."
                    raise ValueError(msg)

            self._run = tlc.Run.from_url(data["run_url"])
            self._settings = Settings(**data["settings"])
            self._tables = data.get("tables", None)
            overrides["data"] = data.get("data", "")  # ty: ignore[invalid-assignment]

        super().__init__(cfg, overrides, _callbacks)

        self._metrics_collection_epochs = set(self._settings.get_metrics_collection_epochs(self.epochs))
        self._train_validator = None
        self._train_equals_val_result = None

        if RANK == -1:
            self._create_run()
            self._log_3lc_parameters()
            self._run.set_status_running()
            self._print_metrics_collection_epochs()
            self._print_task_specific_parameters()

    def train(self):
        """Override the train method to use custom generate_ddp_command function to serialize 3LC data in data
        argument.
        """
        import ultralytics.utils.dist

        ultralytics.engine.trainer.generate_ddp_command = generate_ddp_command
        super().train()
        ultralytics.engine.trainer.generate_ddp_command = ultralytics.utils.dist.generate_ddp_command

    def setup_model(self):
        """Resolve instance embeddings before optimizers, dataloaders or training epochs."""
        from tlc_ultralytics.utils.embeddings import _prepare_instance_embeddings

        checkpoint = super().setup_model()
        if _prepare_instance_embeddings(self.model, self._settings) and RANK in {-1, 0}:
            self._log_3lc_parameters()
        return checkpoint

    def _serialize_state(self) -> str:
        """Serialize the run url, settings and tables to a JSON string.

        :returns: A JSON string with the run url, settings and table URLs.
        """
        return json.dumps(
            {
                "run_url": self._run.url.to_str(),
                "settings": self._settings.to_dict(),
                "data": self.args.data,
                "tables": self._tables or None,
            }
        )

    def _create_run(self) -> None:
        """Create a run."""
        # Create a 3LC run
        description = self._settings.run_description or DEFAULT_TRAIN_RUN_DESCRIPTION

        project_name = self._settings.project_name or self.data["train"].project_name  # ty: ignore[missing-union-attribute]
        self._run = tlc.init(
            project_name=project_name,
            description=description,
            run_name=self._settings.run_name,
            root_url=self._settings.root_url,
        )

        LOGGER.info(f"{TLC_COLORSTR}Created run named '{self._run.url.parts[-1]}' in project {self._run.project_name}.")

    @staticmethod
    def _handle_tables_argument(tables: dict[str, tlc.Table | str | Path | tlc.Url]) -> dict[str, str]:
        """Handle the tables argument and return it as a dictionary of URLs (as strings) to the Tables."""
        table_urls = {}

        for k, v in tables.items():
            if isinstance(v, tlc.Table):
                table_urls[k] = v.url.to_str()
            elif isinstance(v, (str, Path, tlc.Url)):
                table_urls[k] = tlc.Url(v).to_str()
            else:
                raise ValueError(f"Invalid type {type(v)} for split {k} of tables provided directly.")

        return table_urls

    def _log_3lc_parameters(self):
        """Log various data as parameters to the tlc.Run."""
        if "val" in self.data:
            val_url = str(self.data["val"].url)  # ty: ignore[missing-union-attribute]
        else:
            val_url = str(self.data["test"].url)  # ty: ignore[missing-union-attribute]

        parameters = {
            **vars(self.args),  # YOLO arguments
            # 3LC table used for training
            "3LC/train_url": str(self.data.get("train").url),  # ty: ignore[missing-union-attribute]
            "3LC/val_url": val_url,  # 3LC table used for validation
            **{f"3LC/{k}": v for k, v in vars(self._settings).items()},  # 3LC settings
        }

        parameters = {
            key: value if not isinstance(value, Path) else value.as_posix() for key, value in parameters.items()
        }

        self._run.set_parameters(parameters)

    def _print_metrics_collection_epochs(self):
        """Print collection epochs to the console."""

        # Special message when no collection is enabled
        if self._settings.collection_disable:
            message = "No metrics collection is enabled."
        # No collection during training
        elif not self._metrics_collection_epochs:
            message = "Metrics will be collected after training only."
        # Print collection epochs
        else:
            if len(self._metrics_collection_epochs) == 1:
                epoch = str(next(iter(self._metrics_collection_epochs)))
                message = f"Metrics will be collected after training and after epoch {epoch}."
            else:
                epochs = ", ".join(str(epoch) for epoch in sorted(self._metrics_collection_epochs))
                message = f"Metrics will be collected after training and after the following epochs: {epochs}"

        LOGGER.info(f"{TLC_COLORSTR}{message}")

    def _print_task_specific_parameters(self):
        """Print task-specific parameters to the console."""

    def get_dataset(self):
        self.data = check_tlc_dataset(
            self.args.data,
            self._tables,  # ty: ignore[invalid-argument-type]
            self._settings.image_column_name,
            self._settings.label_column_name,
            project_name=self._settings.project_name,
            root_url=self._settings.root_url,
            splits=("train", "val"),
            task=self.args.task,
            settings=self._settings,
        )
        if "val" not in self.data:
            data_test = check_tlc_dataset(
                self.args.data,
                self._tables,  # ty: ignore[invalid-argument-type]
                self._settings.image_column_name,
                self._settings.label_column_name,
                project_name=self._settings.project_name,
                root_url=self._settings.root_url,
                splits=("test",),
                task=self.args.task,
                settings=self._settings,
            )
            self.data["test"] = data_test["test"]

        # Ultralytics builds the loader it validates on during training from `self.data[self.args.split]`, so point
        # the split at the one loaded above: val when there is one, otherwise test.
        if self.args.split not in self.data:
            self.args.split = "val" if "val" in self.data else "test"
        return self.data

    def build_dataset(self, table, mode="train", batch=None):  # ty: ignore[lost-keyword-for-regular-parameter]
        raise NotImplementedError("Subclasses must implement this method.")

    def get_validator(self, dataloader=None):
        if not dataloader:
            dataloader = self.test_loader
        return self._validator_class(  # ty: ignore[missing-attribute]
            dataloader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
            run=self._run,
            settings=self._settings,
            training=True,
        )

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train", pin_memory=True):
        """Construct and return dataloader.

        `pin_memory=False` builds the loader without pinned memory, which Ultralytics otherwise uses for every loader
        the trainer builds.
        """
        sampler = create_sampler(dataset_path, mode, self._settings, distributed=rank != -1)

        original = self._build_dataloader_module.build_dataloader  # ty: ignore[missing-attribute]
        loader_kwargs = {} if pin_memory else {"pin_memory": False}
        self._build_dataloader_module.build_dataloader = partial(build_dataloader, sampler=sampler, **loader_kwargs)  # ty: ignore[missing-attribute]
        try:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        finally:
            self._build_dataloader_module.build_dataloader = original  # ty: ignore[missing-attribute]

    @property
    def train_validator(self):
        """Validator for collecting 3LC metrics on the training set.

        In DDP mode, uses distributed dataloader so each GPU validates its portion.
        Metrics are gathered to RANK 0 in the validator's _post_validation.

        Its dataloader is built without pinned memory, like the one Ultralytics validates on outside of training, and
        its workers are shut down after every pass (see `_collect_on_train_split`). Ultralytics never closes this
        loader, and a live loader keeps its workers and their prefetched batches between passes, pinned ones in host
        memory that PyTorch keeps cached for the rest of the process.
        """
        if not self._train_validator:
            train_validator_dataloader = self.get_dataloader(
                self.data["train"],
                batch_size=self.batch_size if self.args.task == "obb" else self.batch_size * 2,
                rank=RANK,  # Distributed in DDP mode
                mode="val",
                pin_memory=False,
            )
            self._train_validator = self.get_validator(dataloader=train_validator_dataloader)
        return self._train_validator

    def _collect_on_train_split(self, **kwargs):
        """Run the train-split validator, then shut down its dataloader workers until the next collection pass.

        `InfiniteDataLoader.reset()` can't be used for this: before Ultralytics 8.4.158 it starts new workers straight
        away, and `__iter__` only recreates a cleared iterator itself from 8.4.158 on. So the workers are shut down and
        the iterator cleared here, and the iterator is recreated at the start of the next pass.
        """
        try:
            with _restore_random_state():
                dataloader = self.train_validator.dataloader
                if hasattr(dataloader, "close") and dataloader.iterator is None:
                    dataloader.iterator = dataloader._get_iterator()
                self.train_validator(**kwargs)
        finally:
            dataloader = self._train_validator.dataloader if self._train_validator else None
            if hasattr(dataloader, "close"):
                dataloader.close()  # joins the workers
                dataloader.iterator = None

    def validate(self):
        """Perform validation with 3LC metrics collection, also on the training data, if applicable.

        In DDP mode, train_validator uses distributed validation - each GPU validates its portion
        and metrics are gathered to RANK 0. The regular validation (super().validate()) also
        gathers 3LC metrics from all ranks.
        """
        # Validate on the training set, unless the training and validation sets are identical
        # All ranks participate in DDP mode for distributed metrics collection
        if (
            not self._settings.collection_disable
            and not self._settings.collection_val_only
            and self.epoch + 1 in self._metrics_collection_epochs
            and not self._train_equals_val()
        ):
            self._collect_on_train_split(trainer=self)

        # Validate on the validation/test set like usual
        # In DDP mode, 3LC metrics are gathered from all ranks in the validator
        return super().validate()

    def _train_equals_val(self):
        if self._train_equals_val_result is not None:
            return self._train_equals_val_result

        self._train_equals_val_result = self.data["train"] is (self.data.get("val") or self.data["test"])
        if self._train_equals_val_result:
            LOGGER.info(
                f"{TLC_COLORSTR}Training and validation sets are identical. "
                "Skipping duplicate validation on the training set."
            )
        return self._train_equals_val_result

    def final_eval(self):
        """Perform final validation with metrics collection on both train and val sets.

        In DDP mode, uses distributed validation - each GPU validates its portion
        and metrics are gathered to RANK 0.
        """
        # Final validation on training set (all ranks participate in DDP mode)
        if not self._settings.collection_val_only and not self._settings.collection_disable:
            if self.best.exists() and not self._train_equals_val():
                self.train_validator._final_validation = True
                self.train_validator._epoch = self.epoch
                self.train_validator.data = self.data
                self._collect_on_train_split(model=self.best)

        # Mark validator for final validation (all ranks, so gathering works correctly)
        if not self._settings.collection_disable:
            self.validator._final_validation = True  # ty: ignore[invalid-assignment]

        super().final_eval()

        if RANK in {-1, 0}:
            self._save_confidence_metrics()
            self._run.set_status_completed()

            # TEMP(embeddings): embeddings are reduced per validation pass in the
            # validator; drop this run's fitted reducers now that the run is done
            # so a later run cannot inherit a stale embedding space.
            if self._settings.instance_embeddings_dim > 0 or self._settings.image_embeddings_dim > 0:
                from tlc_ultralytics.utils._instance_reduce import _clear_fitted_reducers

                _clear_fitted_reducers(self._run.url.to_str())

    def _save_confidence_metrics(self):
        if self.args.task not in ("detect", "segment", "pose", "obb"):
            return

        try:
            # curves_results format: [[px, py_curve, x_label, y_label], ...]
            # Order: [PR, F1, Precision, Recall] (indices 0-3)
            box_curves = self.validator.metrics.box.curves_results  # ty: ignore[missing-union-attribute]
            px = box_curves[1][0]  # x values (confidence) from F1 curve

            curves = [box_curves[1][1], box_curves[3][1], box_curves[2][1]]  # F1, Recall, Precision
            names = ["F1_score", "Recall", "Precision"]

            if self.args.task == "pose":
                pose_curves = self.validator.metrics.pose.curves_results  # ty: ignore[missing-union-attribute]
                curves.extend([pose_curves[1][1], pose_curves[3][1], pose_curves[2][1]])
                names.extend(["Pose_F1_score", "Pose_Recall", "Pose_Precision"])

            if self.args.task == "segment":
                seg_curves = self.validator.metrics.seg.curves_results  # ty: ignore[missing-union-attribute]
                curves.extend([seg_curves[1][1], seg_curves[3][1], seg_curves[2][1]])
                names.extend(["Seg_F1_score", "Seg_Recall", "Seg_Precision"])

            values = {}
            for py, name in zip(curves, names, strict=False):
                y = smooth(py.mean(0), 0.05)
                values[f"3LC/{name}"] = {"best_val": y.max(), "best_conf": px[np.argmax(y)]}

            self._run.set_parameters(values)
        except Exception as e:
            LOGGER.error(TLC_COLORSTR + f"Failed to save confidence metrics: {e}")

    def save_metrics(self, metrics):
        # Log aggregate metrics after every epoch
        processed_metrics = self._process_metrics(metrics)

        self._run.add_output_value({"epoch": self.epoch + 1, **processed_metrics})

        super().save_metrics(metrics=metrics)

    _metric_replacements: ClassVar[list[tuple[str, str]]] = []

    def _process_metrics(self, metrics):
        result = metrics
        for old, new in self._metric_replacements:
            result = {key.replace(old, new): value for key, value in result.items()}
        return result
