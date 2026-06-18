import io
import unittest
import zipfile

from PIL import Image

from image_workflow import (
    MODEL_DETAILS,
    load_png_images_from_zip,
    parse_point_text,
    validate_png_image,
    verify_output_image,
)


class SimpleUploadedFile:
    def __init__(self, name, file_bytes):
        self.name = name
        self.file_bytes = file_bytes

    def getvalue(self):
        return self.file_bytes


def make_png_bytes(color=(255, 255, 255)):
    image = Image.new("RGB", (80, 80), color)
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    return image_bytes.getvalue()


def make_edge_test_image():
    image = Image.new("RGB", (80, 80), (255, 255, 255))
    for x_position in range(20, 60):
        image.putpixel((x_position, 40), (0, 0, 0))

    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    return image_bytes.getvalue()


class ImageWorkflowTests(unittest.TestCase):
    def test_model_list_uses_qwen_image_2_pro(self):
        model_ids = [model_detail["model_id"] for model_detail in MODEL_DETAILS]
        model_names = [model_detail["display_name"] for model_detail in MODEL_DETAILS]

        self.assertIn("fal-ai/qwen-image-2/pro/edit", model_ids)
        self.assertIn("Qwen Image 2 Pro", model_names)
        self.assertNotIn("fal-ai/bytedance/seedream/v4.5/edit", model_ids)

    def test_parse_point_text_accepts_label_and_plain_points(self):
        points = parse_point_text("P1,10,20\n30,40")

        self.assertEqual(points[0]["label"], "P1")
        self.assertEqual(points[0]["x"], 10)
        self.assertEqual(points[1]["label"], "P2")
        self.assertEqual(points[1]["y"], 40)

    def test_zip_loader_reads_nested_png_files_only(self):
        zip_bytes = io.BytesIO()
        with zipfile.ZipFile(zip_bytes, "w") as zip_file:
            zip_file.writestr("folder/render.png", make_png_bytes())
            zip_file.writestr("folder/readme.txt", "skip")

        uploaded_file = SimpleUploadedFile("renders.zip", zip_bytes.getvalue())
        images = load_png_images_from_zip(uploaded_file, maximum_images=10)

        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]["name"], "folder/render.png")

    def test_validate_png_returns_clean_png_bytes(self):
        clean_bytes = validate_png_image(make_png_bytes())

        self.assertGreater(len(clean_bytes), 0)

    def test_identical_images_verify_successfully(self):
        image_bytes = make_edge_test_image()
        points = parse_point_text("P1,20,40\nP2,40,40\nP3,59,40")

        result = verify_output_image(
            blender_image_bytes=image_bytes,
            output_image_bytes=image_bytes,
            points=points,
            point_source="Enter marked arm-edge points",
            canny_low_threshold=50,
            canny_high_threshold=150,
            dilation_pixels=2,
            equality_tolerance_pixels=0,
            required_match_ratio=1.0,
            maximum_edge_points=1000,
        )

        self.assertEqual(result["metrics"]["decision"], "VERIFIED")
        self.assertEqual(result["metrics"]["matched_point_count"], 3)


if __name__ == "__main__":
    unittest.main()
