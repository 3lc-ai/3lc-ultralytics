from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

import tlc
import yaml
from tlc.helpers import AnnotationHelper, AnnotationType
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import LOGGER, colorstr

from tlc_ultralytics.constants import (
    CLASSIFY_LABEL_COLUMN_NAME,
    DETECTION_LABEL_COLUMN_NAME,
    IMAGE_COLUMN_NAME,
    OBB_LABEL_COLUMN_NAME,
    POSE_LABEL_COLUMN_NAME,
    SEGMENTATION_LABEL_COLUMN_NAME,
    TLC_COLORSTR,
    TLC_PREFIX,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from tlc.schemas._schema import ValueMapLike

    from tlc_ultralytics.settings import Settings


def get_dataset_functions(
    task: Literal["detect", "segment", "pose", "classify", "obb"],
) -> tuple[Callable, Callable]:
    if task == "detect":
        from tlc_ultralytics.detect.utils import check_det_table

        dataset_checker = check_det_dataset
        table_checker = check_det_table
    elif task == "segment":
        from tlc_ultralytics.segment.utils import check_seg_table

        dataset_checker = check_det_dataset
        table_checker = check_seg_table
    elif task == "classify":
        from ultralytics.data.utils import check_cls_dataset

        from tlc_ultralytics.classify.utils import check_cls_table

        dataset_checker = check_cls_dataset
        table_checker = check_cls_table
    elif task == "pose":
        from tlc_ultralytics.pose.utils import check_pose_table

        dataset_checker = check_det_dataset
        table_checker = check_pose_table
    elif task == "obb":
        from tlc_ultralytics.obb.utils import check_obb_table

        dataset_checker = check_det_dataset
        table_checker = check_obb_table
    else:
        raise ValueError(f"Invalid task: {task}")
    return dataset_checker, table_checker


def ensure_root_url_is_scanned(root_url: str | None) -> None:
    """Add `root_url` to the 3LC scan URLs if it is not already covered.

    Tables under a root that is not scanned are missing from the lineage index, so `Table.latest()` fails on them
    and they are not listed in the Dashboard.
    """
    if not root_url:
        return

    config = tlc.configuration.Configuration.instance()  # ty: ignore[missing-attribute]
    root = tlc.Url(root_url).to_absolute()
    covered = [tlc.Url(config.project_root_url)] + [
        tlc.Url(entry["url"] if isinstance(entry, dict) else entry) for entry in config.scan_urls
    ]
    if any(url.to_absolute() == root for url in covered):
        return

    LOGGER.info(f"{TLC_COLORSTR}Adding root_url {root} to the 3LC scan URLs")
    config.scan_urls = [*config.scan_urls, {"url": str(root), "layout": "project"}]


def check_tlc_dataset(  # noqa: C901
    data: str,
    tables: dict[str, tlc.Table | tlc.Url | str] | None,
    image_column_name: str,
    label_column_name: str | None,
    project_name: str | None = None,
    root_url: str | None = None,
    splits: Iterable[str] | None = None,
    task: Literal["detect", "segment", "pose", "classify", "obb"] | None = None,
    settings: Settings | None = None,
) -> dict[str, tlc.Table | dict[float, str] | int]:
    """Get or create tables for YOLO datasets. data is ignored when tables is provided.

    :param data: Path to a dataset
    :param tables: Dictionary of tables, if already created
    :param image_column_name: Name of the column containing image paths
    :param label_column_name: Name of the column containing labels
    :param dataset_checker: Function to check the dataset (yolo implementation, download and checks)
    :param table_creator: Function to create the tables for the YOLO dataset
    :param table_checker: Function to check that a table is compatible with the current task
    :param project_name: Name of the project
    :param root_url: The root URL to create any new tables under. If not provided, the 3LC project root URL is used.
    :param splits: List of splits to parse.
    :return: Dictionary of tables and class names
    """
    dataset_checker, table_checker = get_dataset_functions(task)  # ty: ignore[invalid-argument-type]

    # Table creation needs a concrete name. Existing tables can resolve this default by schema role
    # below, before validation, just like annotation tasks resolve their label columns.
    if task == "classify" and label_column_name is None:
        label_column_name = CLASSIFY_LABEL_COLUMN_NAME
        if settings is not None:
            settings.label_column_name = label_column_name

    if not tables and not isinstance(data, (str, Path)):
        msg = "`data` must be a string. If you are passing tables directly, use the `tables` argument instead."
        raise ValueError(msg)

    if not tables and isinstance(data, str) and data.endswith(".ndjson"):
        msg = (
            "Using NDJson datasets directly is not supported in the YOLO integration. Create a tlc.Table from the "
            f'data with `tlc.Table.from_yolo_ndjson(ndjson_file="{data!s}", ...)` or convert it to a YOLO dataset and '
            "use `tlc.Table.from_yolo_url(...)` or tlc_ultralytics.create_tables_from_yaml_file(...)."
        )
        raise ValueError(msg)

    # If the data starts with the 3LC prefix, parse the YAML file and populate `tables`
    has_prefix = False
    if tables is None and isinstance(data, str) and data.startswith(TLC_PREFIX):
        has_prefix = True
        LOGGER.info(f"{TLC_COLORSTR}Parsing 3LC YAML file data={data} and populating tables")
        tables = parse_3lc_yaml_file(data)  # ty: ignore[invalid-assignment]

    if tables is None:
        resolved_project_name = settings.project_name if settings else project_name
        resolved_project_name = resolved_project_name or _get_default_names(data, "")[0]
        resolved_root_url = settings.root_url if settings else root_url
        ensure_root_url_is_scanned(resolved_root_url)
        splits = splits or ("train", "val", "test", "minival")

        tables = {}
        if task == "classify":
            from tlc_ultralytics.classify.utils import get_or_create_cls_table

            data_dict = dataset_checker(data)

            for key in splits:
                if data_dict.get(key):
                    _, split_dataset_name = _get_default_names(data, key, project_name)
                    try:
                        table = get_or_create_cls_table(
                            key,
                            data_dict,
                            image_column_name=image_column_name,
                            label_column_name=label_column_name,  # ty: ignore[invalid-argument-type]
                            project_name=resolved_project_name,
                            dataset_name=split_dataset_name,
                            table_name="initial",
                            root_url=resolved_root_url,
                            settings=settings,
                        )
                        tables[key] = table

                    except Exception as e:
                        LOGGER.warning(
                            f"{colorstr(key)}: Failed to read or create table for split {key} from {data}: {e!s}"
                        )

        elif task in ["detect", "segment", "pose", "obb"]:
            tables = create_tables_from_yaml_file(
                data, task=task, splits=splits, project_name=resolved_project_name, root_url=resolved_root_url
            )  # ty: ignore[invalid-assignment]

        # Get the latest version when inferring
        for key, table in tables.items():  # ty: ignore[missing-union-attribute]
            tables[key] = table.latest()  # ty: ignore[invalid-assignment, missing-union-attribute]

            if tables[key] != table:  # ty: ignore[not-subscriptable]
                LOGGER.info(
                    f"{colorstr(key)}: Using latest version of table from {data}: {table.url} -> {tables[key].url}"  # ty: ignore[missing-union-attribute, not-subscriptable]
                )
            else:
                LOGGER.info(f"{colorstr(key)}: Using initial version of table from {data}: {tables[key].url}")  # ty: ignore[missing-union-attribute, not-subscriptable]

    else:
        # LOGGER.info(f"{TLC_COLORSTR}Using data directly from tables")
        tables = tables.copy()
        _check_tables(tables)

        # First pass: convert ALL entries to tlc.Table objects (regardless of splits)
        for key, table in tables.items():
            if isinstance(table, (str, Path, tlc.Url)):
                try:
                    table_url = tlc.Url(table)
                    tables[key] = tlc.Table.from_url(table_url)
                except Exception as e:
                    raise ValueError(
                        f"Error loading table from {table} for split '{key}' provided through `tables`."
                    ) from e
            elif isinstance(table, tlc.Table):
                tables[key] = table
            else:
                msg = (
                    f"Invalid type {type(table)} for split {key} provided through `tables`."
                    "Must be a tlc.Table object or a location (string, pathlib.Path or tlc.Url) of a tlc.Table."
                )

                raise ValueError(msg)

        # Log only the tables matching splits
        for key in tables:
            if splits is not None and key not in splits:
                continue

            source = "3LC YAML file" if has_prefix else "provided tables"
            LOGGER.info(f"{colorstr(key)}: Using table {tables[key].url} from {source}")  # ty: ignore[missing-union-attribute]

    if not tables:
        raise ValueError("No tables were found for the requested dataset splits.")
    first_split = next(iter(tables.keys()))

    # Resolve once, before validation, and propagate the names to trainers and validators. All
    # splits share one Settings object, so they must use the same resolved column names.
    image_column_name = resolve_image_column(tables[first_split], image_column_name)  # ty: ignore[invalid-argument-type]
    if task == "classify":
        label_column_name = resolve_classification_label_column(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
    if settings is not None:
        settings.image_column_name = image_column_name
        if task == "classify":
            settings.label_column_name = label_column_name

    for key, table in tables.items():
        if splits is not None and key not in splits:
            continue
        required_columns = [image_column_name]
        if task == "classify":
            required_columns.append(label_column_name)
        for column in required_columns:
            if column not in table.rows_schema.values:  # ty: ignore[missing-union-attribute]
                raise ValueError(
                    f"Split '{key}' in table {table.url} is missing resolved column '{column}'. "  # ty: ignore[missing-union-attribute]
                    f"All splits must use the same column names as split '{first_split}'. "
                    f"Available columns: {', '.join(table.rows_schema.values)}."  # ty: ignore[missing-union-attribute]
                )
        if table_checker is not None:
            table_checker(table, image_column_name, label_column_name)

    # For annotation tasks, resolve the label column against the actual table: apply the task default
    # when unset, then fall back to structural inference when the named/default column is absent (e.g.
    # a bounding-box column not named `bbs`). The resolved path must propagate to value-map extraction
    # below and to dataset construction downstream, so write it back into both the local variable and
    # `settings` (which the trainer/validator read when building datasets).
    if task in ("detect", "segment", "pose", "obb"):
        label_column_name = resolve_annotation_label_path(tables[first_split], label_column_name, task)  # ty: ignore[invalid-argument-type]
        if settings is not None:
            settings.label_column_name = label_column_name

    value_map = get_value_map_from_table(tables[first_split], label_column_name, task)  # ty: ignore[invalid-argument-type]
    names = tlc.helpers.SchemaHelper.to_simple_value_map(value_map)  # ty: ignore[invalid-argument-type]
    if task == "pose":
        kpt_shape = tlc.helpers.KeypointHelper.get_keypoint_shape_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
        flip_idx = tlc.helpers.KeypointHelper.get_flip_indices_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
        keypoint_attributes = tlc.helpers.KeypointHelper.get_keypoint_attributes_from_table(
            tables[first_split],  # ty: ignore[invalid-argument-type]
            label_column_name,  # ty: ignore[invalid-argument-type]
        )
        lines = tlc.helpers.KeypointHelper.get_lines_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
        line_attributes = tlc.helpers.KeypointHelper.get_line_attributes_from_table(
            tables[first_split],  # ty: ignore[invalid-argument-type]
            label_column_name,  # ty: ignore[invalid-argument-type]
        )
        triangles = tlc.helpers.KeypointHelper.get_triangles_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
        triangle_attributes = tlc.helpers.KeypointHelper.get_triangle_attributes_from_table(
            tables[first_split],  # ty: ignore[invalid-argument-type]
            label_column_name,  # ty: ignore[invalid-argument-type]
        )
        oks_sigmas = tlc.helpers.KeypointHelper.get_oks_sigmas_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
        points = tlc.helpers.KeypointHelper.get_points_from_table(tables[first_split], label_column_name)  # ty: ignore[invalid-argument-type]
    else:
        kpt_shape = [17, 3]  # yolo default
        flip_idx, keypoint_attributes, lines, line_attributes, triangles, triangle_attributes, oks_sigmas, points = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    if names is None:
        raise ValueError(f"Failed to get value map for table with Url: {tables[first_split].url}")

    for split, split_table in tables.items():
        if split == first_split:
            continue

        split_value_map = get_value_map_from_table(split_table, label_column_name, task)  # ty: ignore[invalid-argument-type]
        split_names = tlc.helpers.SchemaHelper.to_simple_value_map(split_value_map)  # ty: ignore[invalid-argument-type]

        if split_names is None:
            raise ValueError(f"Failed to get value map for table with Url: {tables[split].url}")

        if split_names != names:
            first_items = set(names.items())
            split_items = set(split_names.items())

            only_in_first = first_items - split_items
            only_in_split = split_items - first_items

            messages = []

            if only_in_first:
                dict_str = "{" + ", ".join(f"{k}: '{v}'" for k, v in only_in_first) + "}"
                messages.append(f"'{first_split}' has categories that '{split}' does not: {dict_str}")
            if only_in_split:
                dict_str = "{" + ", ".join(f"{k}: '{v}'" for k, v in only_in_split) + "}"
                messages.append(f"'{split}' has categories that '{first_split}' does not: {dict_str}")

            error_msg = "All splits must have the same categories, but " + " and ".join(messages)

            raise ValueError(error_msg)

    # Map name indices to 0, 1, ..., n-1
    names_yolo = dict(enumerate(names.values()))
    range_to_3lc_class = dict(enumerate(names))

    ret = {
        **tables,
        "names": names_yolo,
        "names_3lc": value_map,
        "nc": len(names),
        "range_to_3lc_class": range_to_3lc_class,
        "3lc_class_to_range": {v: k for k, v in range_to_3lc_class.items()},
        "channels": 3,  # TODO(Frederik): Read out channels from appropriate place and populate here
        "kpt_shape": kpt_shape,
    }
    if task == "pose":
        if flip_idx is not None:
            ret["flip_idx"] = flip_idx
        if keypoint_attributes is not None:
            ret["keypoint_attributes"] = keypoint_attributes
        if lines is not None:
            ret["lines"] = lines
        if line_attributes is not None:
            ret["line_attributes"] = line_attributes
        if triangles is not None:
            ret["triangles"] = triangles
        if triangle_attributes is not None:
            ret["triangle_attributes"] = triangle_attributes
        if oks_sigmas is not None:
            ret["oks_sigmas"] = oks_sigmas
        if points is not None:
            ret["points"] = points
    return ret  # ty: ignore[invalid-explicit-return]


def _resolve_role_column(
    table: tlc.Table,
    column_name: str,
    *,
    role_attribute: str,
    role: str,
    setting_name: str,
    default_name: str,
) -> str:
    """Keep an existing column choice, or infer a unique top-level column by schema role."""
    columns = table.rows_schema.values
    if column_name in columns:
        return column_name

    candidates = [name for name, schema in columns.items() if getattr(schema.value, role_attribute, None) == role]
    if len(candidates) != 1:
        detail = (
            f"multiple columns have role '{role}': {', '.join(candidates)}"
            if candidates
            else f"no column has role '{role}'"
        )
        raise ValueError(
            f"Cannot resolve {setting_name}='{column_name}' for table {table.url}: {detail}. "
            f"Set Settings.{setting_name} to the desired column. Available columns: {', '.join(columns)}."
        )

    resolved = candidates[0]
    if column_name != default_name:
        LOGGER.warning(
            f"{TLC_COLORSTR}Configured `{setting_name}='{column_name}'` was not found in the table; "
            f"using the auto-detected column '{resolved}' instead."
        )
    return resolved


def resolve_image_column(table: tlc.Table, image_column_name: str = IMAGE_COLUMN_NAME) -> str:
    """Resolve an image column, falling back to a unique column with the image URL role."""
    return _resolve_role_column(
        table,
        image_column_name,
        role_attribute="string_role",
        role="URL/Image",
        setting_name="image_column_name",
        default_name=IMAGE_COLUMN_NAME,
    )


def resolve_classification_label_column(table: tlc.Table, label_column_name: str | None = None) -> str:
    """Resolve a classification label column, falling back to a unique column with the label role."""
    return _resolve_role_column(
        table,
        label_column_name if label_column_name is not None else CLASSIFY_LABEL_COLUMN_NAME,
        role_attribute="number_role",
        role="label",
        setting_name="label_column_name",
        default_name=CLASSIFY_LABEL_COLUMN_NAME,
    )


def resolve_label_value_path(table: tlc.Table, label_column_name: str) -> str:
    """Resolve the value path to the label leaf for a label column in a table.

    Tries the provided path first. If it does not resolve to a value map (e.g. a legacy bounding box table where labels
    live at `bbs.bb_list.label` but the configured default is `bbs.instances_additional_data.label`), falls back to the
    label path of the root column as resolved by `AnnotationHelper`. Returns the provided path unchanged if neither
    resolves.

    :param table: The table to resolve the label path against.
    :param label_column_name: The configured (possibly default) label value path.
    :returns: A value path that resolves to a value map in the table, if one exists.
    """
    if table.get_value_map(label_column_name) is not None:
        return label_column_name

    column_name = label_column_name.split(".")[0]
    try:
        ann = AnnotationHelper.get(table, column_name)
    except (KeyError, ValueError):
        return label_column_name

    if ann.label_path is not None and table.get_value_map(ann.label_path) is not None:
        return ann.label_path
    return label_column_name


class _AnnotationTaskConfig(NamedTuple):
    """Per-task configuration for annotation-column resolution (see `resolve_annotation_label_path`)."""

    annotation_type: AnnotationType
    """The annotation type to infer by when the configured/default column is absent."""

    default_label_path: str
    """The label path used when `label_column_name` is None."""

    task_description: str
    """A human-readable task name for error messages."""

    return_label_path: bool
    """On inference, whether to return the full label value path (detect and segment index a 3-part path downstream)
    or just the root column name (pose and obb, where the dataset and the tlc keypoint/obb helpers take the root
    column)."""


# Per-task configuration for annotation-column resolution, keyed by task.
_ANNOTATION_TASK_CONFIG: dict[str, _AnnotationTaskConfig] = {
    "detect": _AnnotationTaskConfig(
        AnnotationType.BOUNDING_BOXES, DETECTION_LABEL_COLUMN_NAME, "YOLO object detection", True
    ),
    "segment": _AnnotationTaskConfig(
        AnnotationType.SEGMENTATION, SEGMENTATION_LABEL_COLUMN_NAME, "YOLO instance segmentation", True
    ),
    "pose": _AnnotationTaskConfig(AnnotationType.KEYPOINTS, POSE_LABEL_COLUMN_NAME, "YOLO pose estimation", False),
    "obb": _AnnotationTaskConfig(
        AnnotationType.ORIENTED_BOUNDING_BOXES, OBB_LABEL_COLUMN_NAME, "YOLO oriented bounding boxes", False
    ),
}


def _complete_label_column_name(label_column_name: str, default_label_column_name: str) -> str:
    """Create a complete label column name from a potentially partial one.

    Appends the trailing components of the default to a partial path, so a bare root column (e.g. `"boxes"`) becomes a
    full value path (e.g. `"boxes.instances_additional_data.label"`). A path already at least as deep as the default is
    returned unchanged.

    Examples:
        >>> _complete_label_column_name("a", "a")
        "a"
        >>> _complete_label_column_name("a", "a.b.c")
        "a.b.c"
        >>> _complete_label_column_name("a.b.c", "d.e.f")
        "a.b.c"
        >>> _complete_label_column_name("", "a.b.c")
        "a.b.c"
    """
    parts = label_column_name.split(".") if label_column_name else []
    default_parts = default_label_column_name.split(".")

    for i, default_part in enumerate(default_parts):
        if i >= len(parts):
            parts.append(default_part)

    return ".".join(parts)


def resolve_annotation_label_path(
    table: tlc.Table,
    label_column_name: str | None,
    task: Literal["detect", "segment", "pose", "obb"],
) -> str:
    """Resolve the label column path for an annotation task against a table.

    This is the single source of truth for annotation-task label defaults — the trainers and validators pass
    `label_column_name` through unresolved (None when unset). The resolution is uniform across the annotation tasks
    (detect, segment, pose, obb):

    1. When `label_column_name` is None, the task default is used (e.g. `bbs...` for detect).
    2. A partial path (a bare root column like `"boxes"`) is completed against the default's structure so the result is
       a full value path for detect/segment.
    3. If the root column of the resolved path exists in the table, it is returned — the user's explicit choice (or the
       default) is honoured, and the label leaf is resolved later by `resolve_label_value_path`/the task helpers.
    4. Otherwise the annotation column is inferred structurally via `AnnotationHelper.find` (column names are not
       consulted), so tables whose annotation column is not named with the default root work without the user setting
       `label_column_name`. When this fallback overrides an explicitly-configured `label_column_name` (as opposed to
       the deferred None), a warning is logged, since that usually signals a typo or a stale configuration.
    5. If no column of the required annotation type exists, a precise ValueError is raised naming the annotation type
       the table does have (and the right task to use) and the columns present.

    :param table: The table to resolve against.
    :param label_column_name: The configured label path, or None to use the task default.
    :param task: The annotation task.
    :returns: A resolved label path (full value path for detect/segment, root column for pose/obb) whose root column
        exists in the table.
    :raises ValueError: If the column is absent and no annotation column of the required type can be inferred, or if
        `AnnotationHelper.find` matches more than one such column.
    """
    config = _ANNOTATION_TASK_CONFIG[task]

    resolved = label_column_name if label_column_name is not None else config.default_label_path
    resolved = _complete_label_column_name(resolved, config.default_label_path)
    if resolved.split(".")[0] in table.rows_schema.values:
        return resolved

    # The configured/default column is absent — infer it. Asking for BOUNDING_BOXES matches both new
    # and legacy (`bbs.bb_list.label`) bounding-box columns.
    ann = AnnotationHelper.find(table, type=config.annotation_type)
    if ann is not None and ann.label_path is not None:
        # Inferring because an explicitly-configured column was not found likely signals a typo or a stale config —
        # warn so it is not silently ignored. Deferred resolution (label_column_name is None) is the normal path and
        # stays quiet.
        if label_column_name is not None:
            LOGGER.warning(
                f"{TLC_COLORSTR}Configured `label_column_name='{label_column_name}'` was not found in the table; "
                f"using the auto-detected {config.annotation_type.name} column '{ann.name}' instead. Remove "
                "`label_column_name` to rely on auto-detection, or set it to an existing column to silence this."
            )
        return ann.label_path if config.return_label_path else ann.name

    # No column of the required type — produce a precise, actionable message naming what is present.
    columns = ", ".join(f"'{name}'" for name in table.rows_schema.values)
    try:
        other = AnnotationHelper.find(table, type=None)
    except ValueError:
        # More than one annotation column, of differing types, and none of the required type.
        detail = (
            f"the table has multiple annotation columns, but none are the {config.annotation_type.name} "
            "annotations this task requires."
        )
    else:
        if other is not None:
            detail = (
                f"this table has {other.type.name} annotations in column '{other.name}', not the "
                f"{config.annotation_type.name} annotations this task requires. Use the task matching "
                f"{other.type.name} annotations instead."
            )
        else:
            detail = "no annotation columns were found in the table."
    raise ValueError(
        f"Table with url {table.url} is not compatible with {config.task_description}: {detail} "
        f"Columns present: {columns}."
    )


def get_value_map_from_table(
    table: tlc.Table,
    label_column_name: str,
    task: Literal["detect", "segment", "pose", "classify", "obb"],
) -> dict[int, str]:
    if task in ("pose", "obb"):
        column_name = label_column_name.split(".")[0]
        try:
            ann = AnnotationHelper.get(table, column_name)
            assert ann.label_path is not None
            return table.get_value_map(ann.label_path)  # ty: ignore[invalid-explicit-return]
        except (AssertionError, KeyError, ValueError) as e:
            raise ValueError("Failed to get value map from table") from e
    return table.get_value_map(resolve_label_value_path(table, label_column_name))  # ty: ignore[invalid-explicit-return]


class IdentityDict(dict):
    """A class map that returns any missing key unchanged, i.e. a no-op mapping."""

    def __missing__(self, key):
        return key


# Cap how many classes we list in an error message so it stays readable for large datasets
# (COCO has 80 classes; some tables have thousands).
_MAX_LISTED_CLASSES = 10


def _describe_known_classes(value_map: dict[int, str] | None, class_map: dict[int, int]) -> str:
    """Describe the classes a column knows about for an error message, truncating large listings.

    Prefers the human-readable value map (``id -> name``); falls back to the bare known class ids
    when no value map can be resolved. The listing is capped at ``_MAX_LISTED_CLASSES`` so the
    message stays readable for large datasets.

    :param value_map: The column's value map (id -> name), or ``None`` if it could not be resolved.
    :param class_map: The class map, used as a fallback source of known ids.
    :returns: A short, possibly truncated description of the known classes.
    """
    if value_map:
        items = sorted(value_map.items())
        listing = ", ".join(f"{i}: {name!r}" for i, name in items[:_MAX_LISTED_CLASSES])
        if len(items) > _MAX_LISTED_CLASSES:
            listing += f", ... (+{len(items) - _MAX_LISTED_CLASSES} more)"
        return f"Valid classes for this column (id: name): {{{listing}}}."

    ids = sorted(class_map)
    listing = ", ".join(str(i) for i in ids[:_MAX_LISTED_CLASSES])
    if len(ids) > _MAX_LISTED_CLASSES:
        listing += f", ... (+{len(ids) - _MAX_LISTED_CLASSES} more)"
    return f"Valid class ids for this column: [{listing}]."


def map_label(
    class_map: dict[int, int],
    label: int,
    table: tlc.Table,
    label_column_name: str,
    task: Literal["detect", "segment", "pose", "classify", "obb"],
    example_id: int,
) -> int:
    """Map a raw 3LC class id to its contiguous training index via ``class_map``.

    ``class_map`` is the ``3lc_class_to_range`` mapping built from the table's value map. When a
    label in the row data references a class id absent from that value map, a bare lookup raises an
    opaque ``KeyError``. Raise an actionable ``ValueError`` instead, naming the offending id, the
    row, column and table it came from, and the column's known classes. ``IdentityDict`` (used when
    no class map is supplied) never misses.

    :param class_map: Mapping from raw 3LC class id to contiguous training index.
    :param label: The raw 3LC class id to map.
    :param table: The table the label came from, used to build the error message.
    :param label_column_name: The label column the value map belongs to.
    :param task: The task, used to resolve the human-readable value map from the table.
    :param example_id: The example id of the row the label came from, used to locate it in the error.
    :returns: The mapped training index.
    :raises ValueError: If ``label`` is not present in ``class_map``.
    """
    label = int(label)
    if isinstance(class_map, IdentityDict) or label in class_map:
        return class_map[label]

    # Cold path: the id is unknown. Resolve the human-readable value map for the error message,
    # falling back to the bare known ids if the table cannot produce one - the diagnostic must
    # never mask the underlying error.
    column = label_column_name.split(".")[0]
    try:
        value_map = tlc.helpers.SchemaHelper.to_simple_value_map(
            get_value_map_from_table(table, label_column_name, task)  # ty: ignore[invalid-argument-type]
        )
    except Exception:
        value_map = None

    raise ValueError(
        f"Row {example_id} in column '{column}' of table '{table.url}' has an instance with class id "
        f"{label}, which is not present in the column's value map. "
        f"{_describe_known_classes(value_map, class_map)} "
        f"This usually means the table's annotations contain a class id that was deleted from (or never "
        f"added to) the label column's value map. Reconcile the data by adding the missing class id to the "
        f"table's value map, or by editing the offending annotation(s) to use an existing class id."
    )


def parse_3lc_yaml_file(data_file: str) -> dict[str, tlc.Table]:
    """Parse a 3LC YAML file and return the corresponding tables.

    :param data_file: The path to the 3LC YAML file.
    :returns: The tables pointed to by the YAML file.
    """
    # Read the YAML file, removing the prefix
    if not (data_file_url := tlc.Url(data_file.replace(TLC_PREFIX, ""))).exists():
        raise FileNotFoundError(f"Could not find YAML file {data_file_url}")

    data_config = yaml.safe_load(data_file_url.read_text())

    path = data_config.get("path")
    splits = [key for key in data_config if key != "path"]

    tables = {}
    for split in splits:
        # Handle :latest at the end
        if data_config[split].endswith(":latest"):
            latest = True
            split_path = data_config[split][: -len(":latest")]
        else:
            latest = False
            split_path = data_config[split]

        if split_path.startswith("./"):
            LOGGER.debug(f"{TLC_COLORSTR}{split} split path starts with './', removing it.")
            split_path = split_path[2:]

        table_url = tlc.Url(path) / split_path if path else tlc.Url(split_path)

        table = tlc.Table.from_url(table_url)

        if latest:
            table = table.latest()

        tables[split] = table

    return tables


def _check_tables(tables: object):
    if not isinstance(tables, dict):
        msg = f"When providing tables directly, they must be a dictionary, but got type {type(tables)}."
        raise ValueError(msg)

    for key, table in tables.items():
        if not isinstance(table, (str, Path, tlc.Url, tlc.Table)):
            msg = (
                "When providing tables directly, they must be a tlc.Table or a URL to a tlc.Table. "
                f"Got {type(table)} for split {key}.",
            )
            raise ValueError(msg)


def _get_default_names(
    data_path: str | Path,
    split: str,
    project_name: str | None = None,
    dataset_name: str | None = None,
) -> tuple[str, str]:
    """Get default project and dataset names for a split.

    :param data_path: Path to the dataset YAML file or directory.
    :param split: The split name (e.g., 'train', 'val').
    :param project_name: Optional custom project name.
    :param dataset_name: Optional custom dataset name.
    :returns: Tuple of (project_name, dataset_name).
    """
    name = Path(data_path).stem
    project = project_name or f"{name}-YOLO"
    dataset = dataset_name or f"{name}-{split}"
    return project, dataset


def _resolve_pose_kwargs(data_dict: dict, kwargs: dict) -> None:
    """Resolve pose-specific kwargs from the YAML data dict and function arguments.

    Modifies kwargs in-place to include pose-specific parameters.
    """
    _pose_key_mapping = {
        "kpt_shape": "kpt_shape",
        "points": "points",
        "point_attributes": "point_attributes",
        "lines": "lines",
        "line_attributes": "line_attributes",
        "triangles": "triangles",
        "triangle_attributes": "triangle_attributes",
        "flip_indices": "flip_idx",
        "oks_sigmas": "oks_sigmas",
    }

    for kwargs_key, yaml_key in _pose_key_mapping.items():
        kwargs[kwargs_key] = kwargs.get(kwargs_key, None) or data_dict.get(yaml_key, None)

    _required_kwargs = ["kpt_shape", "flip_indices"]

    for required_kwarg in _required_kwargs:
        if kwargs[required_kwarg] is None:
            yaml_key = _pose_key_mapping[required_kwarg]
            text = f"the `{yaml_key}` field" if required_kwarg != yaml_key else ""
            msg = (
                f"`{required_kwarg}` is required for pose estimation, either through the `{required_kwarg}` "
                f"argument or {text} in the YAML file."
            )
            raise ValueError(msg)


def _create_split_table(
    split_paths: str | list[str],
    categories: dict[int, str],
    task: Literal["detect", "segment", "pose", "obb"],
    project_name: str,
    dataset_name: str,
    if_exists: Literal["raise", "reuse", "rename", "overwrite"],
    **kwargs,
) -> tlc.Table:
    """Create a table for a single split, supporting multiple paths."""
    return tlc.Table.from_yolo_url(
        split_paths,
        categories=categories,
        task=task,
        project_name=project_name,
        dataset_name=dataset_name,
        table_name="initial",
        if_exists=if_exists,
        **kwargs,
    )


def _get_existing_table(
    project_name: str | None,
    dataset_name: str | None,
    if_exists: Literal["raise", "reuse", "rename", "overwrite"],
    root_url: str | None = None,
) -> tlc.Table | None:
    """Check if a table already exists and return it if if_exists is 'reuse'."""
    final_table_url = tlc.helpers.ProjectLayout.table_url(
        table_name="initial", dataset_name=dataset_name, project_name=project_name, root_url=root_url
    )

    if not final_table_url.exists():
        return None

    if if_exists == "raise":
        msg = f"Table already exists at URL: {final_table_url}, and `if_exists` is set to `raise`."
        raise FileExistsError(msg)

    if if_exists == "reuse":
        return tlc.Table.from_url(final_table_url)

    return None


@overload
def create_tables_from_yaml_file(  # ty: ignore[inconsistent-overload-implementation]
    dataset: str,
    task: Literal["detect", "segment", "obb"],
    autodownload: bool = True,
    project_name: str | None = None,
    dataset_name: str | None = None,
    root_url: str | None = None,
    splits: Iterable[str] | None = ("train", "val", "test", "minival"),
    **kwargs,
) -> dict[str, tlc.Table]: ...


@overload
def create_tables_from_yaml_file(  # ty: ignore[inconsistent-overload-implementation]
    dataset: str,
    task: Literal["pose"],
    autodownload: bool = True,
    project_name: str | None = None,
    dataset_name: str | None = None,
    root_url: str | None = None,
    splits: Iterable[str] | None = ("train", "val", "test", "minival"),
    kpt_shape: tuple[int, int] | None = None,
    points: list[float] | None = None,
    point_attributes: ValueMapLike | None = None,
    lines: list[int] | None = None,
    line_attributes: ValueMapLike | None = None,
    triangles: list[int] | None = None,
    triangle_attributes: ValueMapLike | None = None,
    flip_indices: list[int] | None = None,
    oks_sigmas: list[float] | None = None,
    **kwargs,
) -> dict[str, tlc.Table]: ...


def create_tables_from_yaml_file(
    dataset: str,
    *,
    task: Literal["detect", "segment", "pose", "obb"],
    autodownload: bool = True,
    project_name: str | None = None,
    dataset_name: str | None = None,
    root_url: str | None = None,
    splits: Iterable[str] = ("train", "val", "test", "minival"),
    if_exists: Literal["raise", "reuse", "rename", "overwrite"] = "reuse",
    **kwargs,
) -> dict[str, tlc.Table]:
    """Create one tlc.Table for each split defined in a YOLO dataset YAML file.

    When a split is defined by a list of locations, one tlc.Table is created for each location and then joined to form
    a single tlc.Table for the split.

    :param dataset: The path to the dataset or dataset descriptor (like a YAML file).
    :param task: The task to create the tables for.
    :param autodownload: Whether to automatically download the dataset if not found, with a download script defined in
       the YAML file. Forwarded to `ultralytics.data.utils.check_det_dataset`.
    :param project_name: The name of the project to create the tables for. If not provided, the project name is set to
       the dataset path stem + "-YOLO".
    :param dataset_name: The name of the dataset to create the tables for. If not provided, the dataset name is set to
       the dataset path stem combined with the split.
    :param root_url: The root URL of the project to create the tables for. By default the 3LC project root URL is used.
    :param splits: The splits to create the tables for.
    :param if_exists: The if exists option to pass to the table creator.
    :param kwargs: Additional keyword arguments to pass to the table creator.
    :returns: A dictionary of tables, keyed by split.
    """
    ensure_root_url_is_scanned(root_url)

    data_dict = check_det_dataset(dataset, autodownload=autodownload)

    # Fast-track: reuse existing tables when if_exists="reuse"
    tables = {}
    for split in splits:
        split_project_name, split_dataset_name = _get_default_names(dataset, split, project_name, dataset_name)
        existing_table = _get_existing_table(split_project_name, split_dataset_name, if_exists, root_url=root_url)
        if existing_table is not None:
            LOGGER.info(f"{TLC_COLORSTR}Using existing table for split {split} from {existing_table.url}")
            tables[split] = existing_table

    # Set up project name
    default_project_name = _get_default_names(dataset, "")[0] if not project_name else project_name
    project_url = tlc.helpers.ProjectLayout.project_url(project_name=default_project_name, root_url=root_url)
    resolved_project_name = project_url.name

    if task == "pose":
        _resolve_pose_kwargs(data_dict, kwargs)

    categories = data_dict.get("names")
    assert isinstance(categories, dict), f"Expected 'names' to be a dictionary, but got {type(categories)}"

    for split in splits:
        if split in tables:
            continue
        split_paths = data_dict.get(split)
        if split_paths is None:
            continue
        _, split_dataset_name = _get_default_names(dataset, split, project_name, dataset_name)
        tables[split] = _create_split_table(
            split_paths,
            categories,
            task,
            resolved_project_name,
            split_dataset_name,
            if_exists,
            root_url=root_url,
            **kwargs,
        )
        LOGGER.info(f"{TLC_COLORSTR}Created table for split {split} with URL: {tables[split].url}")

    return tables
