import base64
import csv
import io
import os
import zipfile

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw


MAXIMUM_IMAGE_BYTES = 20 * 1024 * 1024
MAXIMUM_ZIP_BYTES = 80 * 1024 * 1024
MAXIMUM_IMAGE_PIXELS = 40_000_000

Image.MAX_IMAGE_PIXELS = MAXIMUM_IMAGE_PIXELS


MODEL_DETAILS = [
    {
        "display_name": "Nano Banana Pro",
        "model_id": "fal-ai/nano-banana-pro/edit",
        "arguments": {
            "num_images": 1,
            "aspect_ratio": "auto",
            "output_format": "png",
            "resolution": "1K",
            "sync_mode": True,
        },
    },
    {
        "display_name": "GPT Image 2.0",
        "model_id": "openai/gpt-image-2/edit",
        "arguments": {
            "image_size": "auto",
            "quality": "high",
            "num_images": 1,
            "output_format": "png",
            "sync_mode": True,
        },
    },
    {
        "display_name": "Qwen Image 2 Pro",
        "model_id": "fal-ai/qwen-image-2/pro/edit",
        "arguments": {
            "num_images": 1,
            "output_format": "png",
            "sync_mode": True,
            "enable_safety_checker": True,
        },
    },
]


def validate_png_image(image_bytes):
    if len(image_bytes) > MAXIMUM_IMAGE_BYTES:
        raise ValueError("Image is larger than the allowed 20 MB limit.")

    image = Image.open(io.BytesIO(image_bytes))
    image.verify()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if image.width * image.height > MAXIMUM_IMAGE_PIXELS:
        raise ValueError("Image has too many pixels to process safely.")

    output_buffer = io.BytesIO()
    image.save(output_buffer, format="PNG")
    return output_buffer.getvalue()


def load_single_png(uploaded_file):
    image_bytes = uploaded_file.getvalue()
    clean_image_bytes = validate_png_image(image_bytes)
    return [
        {
            "name": uploaded_file.name,
            "bytes": clean_image_bytes,
        }
    ]


def load_png_images_from_zip(uploaded_file, maximum_images):
    zip_bytes = uploaded_file.getvalue()
    if len(zip_bytes) > MAXIMUM_ZIP_BYTES:
        raise ValueError("ZIP file is larger than the allowed 80 MB limit.")

    loaded_images = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zip_file:
        zip_entries = zip_file.infolist()
        total_uncompressed_bytes = sum(entry.file_size for entry in zip_entries)

        if total_uncompressed_bytes > MAXIMUM_ZIP_BYTES:
            raise ValueError("ZIP contents are larger than the allowed 80 MB limit.")

        for zip_entry in zip_entries:
            file_name = zip_entry.filename

            if zip_entry.is_dir():
                continue

            if file_name.startswith("__MACOSX/"):
                continue

            if not file_name.lower().endswith(".png"):
                continue

            if zip_entry.file_size > MAXIMUM_IMAGE_BYTES:
                continue

            image_bytes = zip_file.read(zip_entry)
            clean_image_bytes = validate_png_image(image_bytes)
            loaded_images.append(
                {
                    "name": file_name,
                    "bytes": clean_image_bytes,
                }
            )

            if len(loaded_images) >= maximum_images:
                break

    return loaded_images


def image_bytes_to_data_uri(image_bytes):
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    return "data:image/png;base64," + encoded_image


def data_uri_to_bytes(data_uri):
    header, encoded_data = data_uri.split(",", 1)
    return base64.b64decode(encoded_data)


def download_image_bytes(image_url):
    if image_url.startswith("data:"):
        return data_uri_to_bytes(image_url)

    response = requests.get(image_url, timeout=120)
    response.raise_for_status()
    return response.content


def call_fal_edit_model(fal_api_key, model_detail, image_bytes, prompt):
    import fal_client

    previous_fal_key = os.environ.get("FAL_KEY")
    os.environ["FAL_KEY"] = fal_api_key

    try:
        model_arguments = dict(model_detail["arguments"])
        model_arguments["prompt"] = prompt
        model_arguments["image_urls"] = [image_bytes_to_data_uri(image_bytes)]

        result = fal_client.subscribe(
            model_detail["model_id"],
            arguments=model_arguments,
            with_logs=False,
        )
    finally:
        if previous_fal_key is None:
            os.environ.pop("FAL_KEY", None)
        else:
            os.environ["FAL_KEY"] = previous_fal_key

    response_images = result.get("images", [])
    if not response_images:
        raise RuntimeError("The model did not return any images.")

    output_url = response_images[0].get("url")
    if not output_url:
        raise RuntimeError("The returned image does not contain a URL.")

    output_bytes = download_image_bytes(output_url)
    clean_output_bytes = validate_png_image(output_bytes)

    return {
        "model_name": model_detail["display_name"],
        "model_id": model_detail["model_id"],
        "image_url": output_url,
        "bytes": clean_output_bytes,
    }


def run_all_edit_models(fal_api_key, source_image, prompt):
    model_results = []

    for model_detail in MODEL_DETAILS:
        try:
            result = call_fal_edit_model(
                fal_api_key,
                model_detail,
                source_image["bytes"],
                prompt,
            )
            result["status"] = "success"
        except Exception as error:
            result = {
                "model_name": model_detail["display_name"],
                "model_id": model_detail["model_id"],
                "status": "error",
                "error": str(error),
                "bytes": None,
                "image_url": "",
            }

        model_results.append(result)

    return {
        "source_name": source_image["name"],
        "source_bytes": source_image["bytes"],
        "model_results": model_results,
    }


def image_bytes_to_pil_image(image_bytes):
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def image_bytes_to_array(image_bytes, target_size=None):
    image = image_bytes_to_pil_image(image_bytes)

    if target_size is not None:
        image = image.resize(target_size, Image.Resampling.LANCZOS)

    return np.asarray(image)


def make_canny_edge_mask(image_array, low_threshold, high_threshold):
    gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    edge_mask = cv2.Canny(gray_image, low_threshold, high_threshold)
    return edge_mask


def dilate_mask(mask, pixels):
    kernel_size = pixels * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    return cv2.dilate(mask, kernel, iterations=1)


def make_distance_map(edge_mask):
    inverse_mask = np.where(edge_mask > 0, 0, 1).astype(np.uint8)
    return cv2.distanceTransform(inverse_mask, cv2.DIST_L2, 5)


def parse_point_text(point_text):
    points = []

    for line_number, raw_line in enumerate(point_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = [part.strip() for part in line.split(",")]

        if len(parts) == 2:
            label = f"P{len(points) + 1}"
            x_text, y_text = parts
        elif len(parts) == 3:
            label, x_text, y_text = parts
        else:
            raise ValueError(
                f"Line {line_number} must be x,y or label,x,y."
            )

        points.append(
            {
                "label": label,
                "x": int(round(float(x_text))),
                "y": int(round(float(y_text))),
            }
        )

    return points


def sample_points_from_edge_mask(edge_mask, maximum_points):
    y_positions, x_positions = np.where(edge_mask > 0)

    if len(x_positions) == 0:
        return []

    point_count = len(x_positions)

    if point_count > maximum_points:
        selected_indexes = np.linspace(
            0,
            point_count - 1,
            maximum_points,
            dtype=int,
        )
    else:
        selected_indexes = np.arange(point_count)

    points = []
    for point_number, selected_index in enumerate(selected_indexes, start=1):
        points.append(
            {
                "label": f"E{point_number}",
                "x": int(x_positions[selected_index]),
                "y": int(y_positions[selected_index]),
            }
        )

    return points


def keep_points_inside_image(points, width, height):
    clean_points = []

    for point in points:
        x_position = int(point["x"])
        y_position = int(point["y"])

        if 0 <= x_position < width and 0 <= y_position < height:
            clean_points.append(point)

    return clean_points


def distances_at_points(distance_map, points):
    distances = []

    for point in points:
        x_position = int(point["x"])
        y_position = int(point["y"])
        distances.append(float(distance_map[y_position, x_position]))

    return np.array(distances, dtype=np.float32)


def edge_mask_to_preview(edge_mask):
    preview_array = np.where(edge_mask > 0, 255, 0).astype(np.uint8)
    preview_array = np.stack([preview_array, preview_array, preview_array], axis=2)
    return Image.fromarray(preview_array)


def make_distance_overlay(image_array, points, point_matches):
    overlay_image = Image.fromarray(image_array).convert("RGB")
    image_draw = ImageDraw.Draw(overlay_image)

    for point, point_matches_edge in zip(points, point_matches):
        x_position = int(point["x"])
        y_position = int(point["y"])
        point_color = (35, 160, 100) if point_matches_edge else (220, 65, 65)
        image_draw.ellipse(
            [
                x_position - 4,
                y_position - 4,
                x_position + 4,
                y_position + 4,
            ],
            fill=point_color,
            outline=(255, 255, 255),
            width=1,
        )

    return overlay_image


def verify_output_image(
    blender_image_bytes,
    output_image_bytes,
    points,
    point_source,
    canny_low_threshold,
    canny_high_threshold,
    dilation_pixels,
    equality_tolerance_pixels,
    required_match_ratio,
    maximum_edge_points,
):
    blender_array = image_bytes_to_array(blender_image_bytes)
    target_size = (blender_array.shape[1], blender_array.shape[0])
    output_array = image_bytes_to_array(output_image_bytes, target_size=target_size)

    blender_edge_mask = make_canny_edge_mask(
        blender_array,
        canny_low_threshold,
        canny_high_threshold,
    )
    output_edge_mask = make_canny_edge_mask(
        output_array,
        canny_low_threshold,
        canny_high_threshold,
    )

    blender_dilated_edge_mask = dilate_mask(blender_edge_mask, dilation_pixels)
    output_dilated_edge_mask = dilate_mask(output_edge_mask, dilation_pixels)

    if point_source == "Use Blender edge pixels":
        points = sample_points_from_edge_mask(
            blender_dilated_edge_mask,
            maximum_edge_points,
        )

    points = keep_points_inside_image(
        points,
        width=target_size[0],
        height=target_size[1],
    )

    if not points:
        raise ValueError("No valid points are available for verification.")

    blender_distance_map = make_distance_map(blender_dilated_edge_mask)
    output_distance_map = make_distance_map(output_dilated_edge_mask)

    blender_distances = distances_at_points(blender_distance_map, points)
    output_distances = distances_at_points(output_distance_map, points)
    absolute_differences = np.abs(blender_distances - output_distances)
    point_matches = absolute_differences <= equality_tolerance_pixels
    match_ratio = float(point_matches.mean())
    passed = match_ratio >= required_match_ratio

    metrics = {
        "point_count": int(len(points)),
        "matched_point_count": int(point_matches.sum()),
        "match_ratio": match_ratio,
        "mean_blender_distance": float(blender_distances.mean()),
        "mean_output_distance": float(output_distances.mean()),
        "mean_difference": float(absolute_differences.mean()),
        "maximum_difference": float(absolute_differences.max()),
        "decision": "VERIFIED" if passed else "DISCARDED",
    }

    return {
        "metrics": metrics,
        "points": points,
        "blender_edge_preview": edge_mask_to_preview(blender_edge_mask),
        "blender_dilated_preview": edge_mask_to_preview(blender_dilated_edge_mask),
        "output_edge_preview": edge_mask_to_preview(output_edge_mask),
        "output_dilated_preview": edge_mask_to_preview(output_dilated_edge_mask),
        "output_overlay": make_distance_overlay(
            output_array,
            points,
            point_matches,
        ),
    }


def make_results_zip(verified_items, manifest_rows):
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for item in verified_items:
            zip_file.writestr(item["file_name"], item["bytes"])

        manifest_buffer = io.StringIO()
        field_names = [
            "source_name",
            "model_name",
            "decision",
            "point_count",
            "matched_point_count",
            "match_ratio",
            "mean_difference",
            "maximum_difference",
        ]
        writer = csv.DictWriter(manifest_buffer, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(manifest_rows)
        zip_file.writestr("verification_manifest.csv", manifest_buffer.getvalue())

    return zip_buffer.getvalue()
