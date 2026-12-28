"""Self-contained interactive HTML viewer builder for mlviz datasets."""

from __future__ import annotations

import html as html_escape
import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Any, Final

from mlviz.labels import Segmentation
from mlviz.media import ImageFormat, encode_photo_uri, shrunk_to
from mlviz.renderers import (
    RenderContext,
    RendererRegistry,
    default_registry,
    format_number,
)
from mlviz.sample import Dataset, FieldSchema, Image

DEFAULT_MAX_SIDE: Final = 512
DEFAULT_IMAGE_FORMAT: Final[ImageFormat] = "webp"
DEFAULT_IMAGE_QUALITY: Final = 82
_MAX_STRING_FILTER_OPTIONS: Final = 12
_GROUP_SEPARATORS: Final = ("/", ".", "_", ":")
_MAX_ASPECT_RATIO_DRIFT: Final = 0.02


def _validate_segmentation_alignment(
    sample_id: str,
    field_name: str,
    label: Segmentation,
    image: Image,
) -> None:
    """Reject segmentation masks whose aspect ratio diverges from the base image before resizing."""
    if not label.masks:
        return
    mask_h, mask_w = next(iter(label.masks.values())).shape
    image_ratio = image.width / image.height
    mask_ratio = mask_w / mask_h
    if abs((mask_ratio / image_ratio) - 1.0) > _MAX_ASPECT_RATIO_DRIFT:
        raise ValueError(
            f"Sample {sample_id!r} field {field_name!r}: segmentation mask shape ({mask_h}, {mask_w}) "
            f"does not match image aspect ratio ({image.height}, {image.width})."
        )


def _short_field_label(field_name: str, group: str | None) -> str:
    if not group:
        return field_name
    for sep in _GROUP_SEPARATORS:
        prefix = f"{group}{sep}"
        if field_name.startswith(prefix) and len(field_name) > len(prefix):
            return field_name[len(prefix) :]
    return field_name


def _sanitize_metadata(
    raw: dict[str, bool | int | float | str],
) -> tuple[dict[str, bool | int | float | str | None], dict[str, str]]:
    """Convert non-finite floats into JSON-safe ``None`` while keeping honest display strings."""
    cleaned: dict[str, bool | int | float | str | None] = {}
    display: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(value, bool):
            cleaned[key] = value
            display[key] = "true" if value else "false"
        elif isinstance(value, float) and not math.isfinite(value):
            cleaned[key] = None
            display[key] = format_number(value)
        elif isinstance(value, (int, float)):
            cleaned[key] = value
            display[key] = format_number(float(value))
        else:
            cleaned[key] = value
            display[key] = value
    return cleaned, display


def _build_metadata_schema(dataset: Dataset, sanitized_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    schema: list[dict[str, Any]] = []
    for key in dataset.metadata_keys():
        present = [row[key] for row in sanitized_rows if key in row]
        non_none = [val for val in present if val is not None]
        raw_values = [sample.metadata[key] for sample in dataset.samples if key in sample.metadata]
        has_non_finite = any(isinstance(val, float) and not math.isfinite(val) for val in raw_values)

        if non_none and all(isinstance(val, bool) for val in non_none):
            schema.append({"key": key, "type": "boolean", "options": ["true", "false"]})
        elif (non_none or has_non_finite) and all(
            isinstance(val, (int, float)) and not isinstance(val, bool) for val in non_none
        ):
            floats = [float(val) for val in non_none]
            entry: dict[str, Any] = {
                "key": key,
                "type": "number",
                "has_non_finite": has_non_finite,
            }
            if floats:
                entry["min"] = min(floats)
                entry["max"] = max(floats)
            else:
                entry["min"] = None
                entry["max"] = None
            schema.append(entry)
        else:
            unique = sorted({str(val) for val in non_none})
            entry = {"key": key, "type": "string"}
            if 1 <= len(unique) <= _MAX_STRING_FILTER_OPTIONS:
                entry["options"] = unique
            schema.append(entry)
    return schema


def build_viewer_payload(
    dataset: Dataset,
    *,
    title: str | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    image_format: ImageFormat = DEFAULT_IMAGE_FORMAT,
    image_quality: int = DEFAULT_IMAGE_QUALITY,
    registry: RendererRegistry | None = None,
) -> dict[str, Any]:
    """Serialize a ``Dataset`` into the JSON payload consumed by the standalone HTML viewer.

    Args:
        dataset (Dataset): Collection of samples and optional field schemas to visualize.
        title (str | None): Optional report heading; defaults to ``dataset.name``.
        max_side (int | None): Optional longest-edge cap applied identically to photos and masks.
        image_format (ImageFormat): Encoding format for base photos (``"webp"``, ``"jpeg"``, ``"png"``).
        image_quality (int): Compression quality in ``[1, 100]`` for lossy formats.
        registry (RendererRegistry | None): Optional custom renderer registry; uses built-ins if ``None``.

    Returns:
        dict[str, Any]: Strictly JSON-serializable payload (no ``NaN`` or ``Infinity`` values).
    """
    active_registry = registry if registry is not None else default_registry()
    palettes = dataset.resolve_palettes()
    ordered_fields = dataset.field_names()

    field_leaves: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in ordered_fields}
    field_has_overlays: dict[str, bool] = {name: False for name in ordered_fields}
    field_has_badges: dict[str, bool] = {name: False for name in ordered_fields}
    tag_counts: dict[str, int] = {}
    samples_payload: list[dict[str, Any]] = []
    sanitized_meta_rows: list[dict[str, Any]] = []

    for index, sample in enumerate(dataset.samples):
        photo_uri = encode_photo_uri(
            sample.image.pixels,
            max_side=max_side,
            fmt=image_format,
            quality=image_quality,
        )
        target_size = shrunk_to(sample.image.width, sample.image.height, max_side)
        width, height = target_size if target_size is not None else sample.image.size

        sample_id = sample.id if sample.id is not None else f"#{index + 1}"
        overlays: list[dict[str, str]] = []
        badges: list[dict[str, Any]] = []
        seen_leaves_in_sample: set[tuple[str, str]] = set()

        for field_name in ordered_fields:
            label = sample.fields.get(field_name)
            if label is None:
                continue
            if isinstance(label, Segmentation):
                _validate_segmentation_alignment(sample_id, field_name, label, sample.image)
            context = RenderContext(
                field=field_name,
                colors=palettes.get(field_name, {}),
                max_side=max_side,
            )
            rendered = active_registry.render(label, context)
            if rendered.overlays:
                field_has_overlays[field_name] = True
            if rendered.badges:
                field_has_badges[field_name] = True

            for layer in rendered.overlays:
                overlays.append(
                    {
                        "key": layer.key,
                        "field": layer.field,
                        "leaf": layer.leaf,
                        "kind": layer.kind,
                        "color": layer.color,
                        "uri": layer.uri,
                    }
                )
                leaf_entry = field_leaves[field_name].setdefault(
                    layer.leaf,
                    {
                        "key": layer.key,
                        "leaf": layer.leaf,
                        "color": layer.color,
                        "ink": layer.color,
                        "kind": layer.kind,
                        "count": 0,
                    },
                )
                marker = (field_name, layer.leaf)
                if marker not in seen_leaves_in_sample:
                    seen_leaves_in_sample.add(marker)
                    leaf_entry["count"] += 1

            for badge in rendered.badges:
                badges.append(
                    {
                        "key": badge.key,
                        "field": badge.field,
                        "leaf": badge.leaf,
                        "kind": badge.kind,
                        "text": badge.text,
                        "color": badge.color,
                        "ink": badge.ink_color,
                        "confidence": badge.confidence,
                    }
                )
                leaf_entry = field_leaves[field_name].setdefault(
                    badge.leaf,
                    {
                        "key": badge.key,
                        "leaf": badge.leaf,
                        "color": badge.color,
                        "ink": badge.ink_color,
                        "kind": badge.kind,
                        "count": 0,
                    },
                )
                marker = (field_name, badge.leaf)
                if marker not in seen_leaves_in_sample:
                    seen_leaves_in_sample.add(marker)
                    leaf_entry["count"] += 1

        for tag in sample.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

        cleaned_meta, display_meta = _sanitize_metadata(sample.metadata)
        sanitized_meta_rows.append(cleaned_meta)
        samples_payload.append(
            {
                "index": index,
                "id": sample_id,
                "source": sample.image.source,
                "width": width,
                "height": height,
                "photo_uri": photo_uri,
                "tags": list(sample.tags),
                "metadata": cleaned_meta,
                "metadata_display": display_meta,
                "overlays": overlays,
                "badges": badges,
            }
        )

    groups_payload = _build_groups_payload(
        ordered_fields,
        dataset.schema,
        field_leaves,
        field_has_overlays,
        field_has_badges,
    )
    tags_payload = [{"name": name, "count": tag_counts[name]} for name in sorted(tag_counts)]
    metadata_schema = _build_metadata_schema(dataset, sanitized_meta_rows)

    return {
        "title": title if title is not None else dataset.name,
        "sample_count": len(dataset.samples),
        "groups": groups_payload,
        "tags": tags_payload,
        "metadata_schema": metadata_schema,
        "samples": samples_payload,
    }


def _build_groups_payload(
    ordered_fields: tuple[str, ...],
    schema: dict[str, FieldSchema],
    field_leaves: dict[str, dict[str, dict[str, Any]]],
    field_has_overlays: dict[str, bool],
    field_has_badges: dict[str, bool],
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    grouped_index: dict[str, int] = {}

    for field_name in ordered_fields:
        leaves_map = field_leaves[field_name]
        if not leaves_map:
            continue
        field_schema = schema.get(field_name)
        group_name = field_schema.group if field_schema is not None else None
        field_entry = {
            "name": field_name,
            "short_label": _short_field_label(field_name, group_name),
            "group": group_name,
            "has_overlays": field_has_overlays[field_name],
            "has_badges": field_has_badges[field_name],
            "leaves": [leaves_map[leaf] for leaf in sorted(leaves_map)],
        }
        if group_name is None:
            groups.append({"group": None, "fields": [field_entry]})
        elif group_name in grouped_index:
            groups[grouped_index[group_name]]["fields"].append(field_entry)
        else:
            grouped_index[group_name] = len(groups)
            groups.append({"group": group_name, "fields": [field_entry]})
    return groups


def _read_asset(filename: str) -> str:
    return files("mlviz.assets").joinpath(filename).read_text(encoding="utf-8")


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return raw.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html(
    dataset: Dataset,
    *,
    title: str | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    image_format: ImageFormat = DEFAULT_IMAGE_FORMAT,
    image_quality: int = DEFAULT_IMAGE_QUALITY,
    registry: RendererRegistry | None = None,
) -> str:
    """Render a ``Dataset`` as a single self-contained HTML5 document.

    All CSS, JavaScript, image payloads, and transparent mask overlays are inlined with zero
    external network requests so the output works offline and inside sandboxed iframes.
    """
    payload = build_viewer_payload(
        dataset,
        title=title,
        max_side=max_side,
        image_format=image_format,
        image_quality=image_quality,
        registry=registry,
    )
    css = _read_asset("viewer.css")
    js = _read_asset("viewer.js")
    data_json = _safe_json_for_script(payload)
    escaped_title = html_escape.escape(str(payload["title"]))
    return (
        "<!doctype html>\n"
        '<html lang="en" data-theme="dark">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escaped_title} — mlviz</title>\n"
        f"<style>\n{css}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<div id="mlviz-root" class="app-shell"></div>\n'
        f'<script id="mlviz-data" type="application/json">{data_json}</script>\n'
        f"<script>\n{js}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def save_html(
    dataset: Dataset,
    path: str | Path,
    *,
    title: str | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    image_format: ImageFormat = DEFAULT_IMAGE_FORMAT,
    image_quality: int = DEFAULT_IMAGE_QUALITY,
    registry: RendererRegistry | None = None,
) -> Path:
    """Render a ``Dataset`` to HTML and write it to ``path``, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = render_html(
        dataset,
        title=title,
        max_side=max_side,
        image_format=image_format,
        image_quality=image_quality,
        registry=registry,
    )
    target.write_text(content, encoding="utf-8")
    return target
