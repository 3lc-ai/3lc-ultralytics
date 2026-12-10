from __future__ import annotations

from typing import TYPE_CHECKING

import tlc
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import ROOT, YAML

if TYPE_CHECKING:
    from tlc_ultralytics.settings import Settings


def get_or_create_cls_table(
    key: str,
    data_dict: dict[str, object],
    image_column_name: str,
    label_column_name: str,
    project_name: str,
    dataset_name: str,
    table_name: str,
    root_url: str | None = None,
    settings: Settings | None = None,
) -> tlc.Table:
    """Get or create a classification table from a dataset dictionary.

    :param data_dict: Dictionary of dataset information
    :param project_name: Name of the project
    :param dataset_name: Name of the dataset
    :param table_name: Name of the table
    :param image_column_name: Name of the column containing image paths
    :param label_column_name: Name of the column containing labels
    :param root_url: The root URL to create the table under. If not provided, the 3LC project root URL is used.
    :return: A tlc.Table.from_image_folder() table
    """

    # Special handling for ImageNet
    is_imagenet = (
        isinstance(data_dict["names"], dict)
        and isinstance(data_dict["names"][0], str)
        and data_dict["names"][0].startswith("n0")
    )

    if is_imagenet:
        label_overrides = YAML.load(ROOT / "cfg/datasets/ImageNet.yaml")["map"]
        label_overrides = {
            k: tlc.schemas.MapElement(internal_name=k, display_name=v) for k, v in label_overrides.items()
        }
    else:
        label_overrides = None

    return tlc.Table.from_image_folder(
        root=data_dict[key],  # ty: ignore[invalid-argument-type]
        image_column_name=image_column_name,
        label_column_name=label_column_name,
        project_name=project_name,
        dataset_name=dataset_name,
        table_name=table_name,
        root_url=root_url,
        extensions=IMG_FORMATS,
        if_exists="reuse",
        add_weight_column=True,
        description="Created with 3LC YOLO integration",
        label_overrides=label_overrides,  # ty: ignore[invalid-argument-type]
    )


def check_cls_table(table: tlc.Table, image_column_name: str, label_column_name: str) -> None:
    """Check that a table is compatible with the current task."""
    row_schema = table.rows_schema.values

    try:
        # Check for image and label columns in schema
        assert image_column_name in row_schema, (
            f"Image column '{image_column_name}' not found. Available columns: {', '.join(row_schema)}. "
            "Try providing your 'image_column_name' as an argument if you have a different column name."
        )
        assert label_column_name in row_schema, (
            f"Label column '{label_column_name}' not found. Available columns: {', '.join(row_schema)}. "
            "Try providing your 'label_column_name' as an argument if you have a different column name."
        )

        # Check for desired roles
        assert getattr(row_schema[image_column_name].value, "string_role", None) == "URL/Image", (
            f"Image column '{image_column_name}' must have role 'URL/Image'."
        )
        assert getattr(row_schema[label_column_name].value, "number_role", None) == "label", (
            f"Label column '{label_column_name}' must have role 'label'."
        )
    except AssertionError as e:
        raise ValueError(f"Table {table.url} is not compatible with YOLO classification: {e}") from e
