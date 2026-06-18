import io

import pandas as pd
import streamlit as st

from image_workflow import (
    MODEL_DETAILS,
    image_bytes_to_pil_image,
    load_png_images_from_zip,
    load_single_png,
    make_results_zip,
    parse_point_text,
    run_all_edit_models,
    validate_png_image,
    verify_output_image,
)


st.set_page_config(
    page_title="Blender Image Editor and Verifier",
    layout="wide",
)


st.markdown(
    """
    <style>
    .stApp {
        background: #f7faf9;
        color: #18242a;
    }

    h1, h2, h3 {
        color: #13292f;
        letter-spacing: 0;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe7e4;
        border-radius: 8px;
        padding: 12px;
    }

    section[data-testid="stSidebar"] {
        background: #edf5f3;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_state():
    if "edit_results" not in st.session_state:
        st.session_state["edit_results"] = []

    if "verification_results" not in st.session_state:
        st.session_state["verification_results"] = []


def show_header():
    st.title("Blender Image Editor and Verifier")
    st.write(
        "Upload Blender render PNGs, edit each image with three fal models, "
        "then verify output edges against the Blender reference."
    )


def get_api_key():
    st.sidebar.header("API")
    api_key = st.sidebar.text_input(
        "fal.ai API Key",
        type="password",
        placeholder="Paste fal key here",
    )
    st.sidebar.caption("The key is only used for this running session.")
    return api_key


def load_uploaded_blender_images():
    st.subheader("Import Blender Render Image")

    input_type = st.radio(
        "Choose input type",
        ["Single PNG file", "ZIP file with nested PNG files"],
        horizontal=True,
    )

    maximum_images = st.number_input(
        "Maximum images to process from this upload",
        min_value=1,
        max_value=100,
        value=5,
        step=1,
    )

    if input_type == "Single PNG file":
        uploaded_file = st.file_uploader(
            "Upload one Blender PNG file",
            type=["png"],
            accept_multiple_files=False,
        )
        if uploaded_file is None:
            return []
        return load_single_png(uploaded_file)

    uploaded_file = st.file_uploader(
        "Upload one ZIP file",
        type=["zip"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        return []

    return load_png_images_from_zip(uploaded_file, int(maximum_images))


def show_input_preview(source_images):
    if not source_images:
        st.info("Upload a PNG or ZIP file to start.")
        return

    st.success(f"Loaded {len(source_images)} PNG image(s).")

    preview_columns = st.columns(min(3, len(source_images)))
    for image_index, source_image in enumerate(source_images[:3]):
        with preview_columns[image_index % len(preview_columns)]:
            st.image(
                image_bytes_to_pil_image(source_image["bytes"]),
                caption=source_image["name"],
                use_container_width=True,
            )


def edit_images_tab(api_key):
    source_images = load_uploaded_blender_images()
    show_input_preview(source_images)

    st.subheader("Prompt")
    prompt = st.text_area(
        "Edit prompt",
        value=(
            "Convert this Blender render into a realistic image while "
            "preserving the arm edge, wrist shape, pose, and visible geometry."
        ),
        height=120,
    )

    expected_call_count = len(source_images) * len(MODEL_DETAILS)
    st.caption(f"This run will make {expected_call_count} API call(s).")

    run_button_clicked = st.button(
        "Run Image Editing",
        type="primary",
        disabled=not source_images,
    )

    if run_button_clicked:
        if not api_key:
            st.error("Enter your fal.ai API key first.")
            return

        if not prompt.strip():
            st.error("Enter a prompt first.")
            return

        st.session_state["edit_results"] = []
        progress_bar = st.progress(0)
        total_items = len(source_images)

        for image_index, source_image in enumerate(source_images, start=1):
            st.write(f"Processing {source_image['name']}")
            edit_result = run_all_edit_models(api_key, source_image, prompt)
            st.session_state["edit_results"].append(edit_result)
            progress_bar.progress(image_index / total_items)

        st.success("Editing finished.")

    show_edit_results()


def show_edit_results():
    edit_results = st.session_state["edit_results"]
    if not edit_results:
        return

    st.subheader("Model Outputs")

    for edit_result in edit_results:
        st.markdown(f"### {edit_result['source_name']}")
        columns = st.columns(4)

        with columns[0]:
            st.image(
                image_bytes_to_pil_image(edit_result["source_bytes"]),
                caption="Blender Input",
                use_container_width=True,
            )

        for column_index, model_result in enumerate(edit_result["model_results"], start=1):
            with columns[column_index]:
                st.markdown(f"**{model_result['model_name']}**")

                if model_result["status"] == "success":
                    st.image(
                        image_bytes_to_pil_image(model_result["bytes"]),
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download",
                        data=model_result["bytes"],
                        file_name=f"{model_result['model_name']}.png",
                        mime="image/png",
                        key=f"download-{edit_result['source_name']}-{model_result['model_name']}",
                    )
                else:
                    st.error(model_result["error"])


def get_output_images_from_edit_results():
    edit_results = st.session_state["edit_results"]
    if not edit_results:
        return None, []

    source_names = [edit_result["source_name"] for edit_result in edit_results]
    selected_source_name = st.selectbox(
        "Use outputs from edit tab",
        source_names,
    )

    for edit_result in edit_results:
        if edit_result["source_name"] == selected_source_name:
            output_images = []
            for model_result in edit_result["model_results"]:
                if model_result["status"] == "success":
                    output_images.append(
                        {
                            "name": model_result["model_name"] + ".png",
                            "model_name": model_result["model_name"],
                            "bytes": model_result["bytes"],
                        }
                    )
            return edit_result, output_images

    return None, []


def load_manual_output_images(uploaded_output_files):
    output_images = []

    for uploaded_output_file in uploaded_output_files:
        image_bytes = validate_png_image(uploaded_output_file.getvalue())
        output_images.append(
            {
                "name": uploaded_output_file.name,
                "model_name": uploaded_output_file.name,
                "bytes": image_bytes,
            }
        )

    return output_images


def verification_tab():
    st.subheader("Verification")
    st.write(
        "The verifier makes Canny edges, dilates them by the selected pixel "
        "radius, then compares point-to-edge distances between the Blender "
        "image and each output image."
    )

    source_mode = st.radio(
        "Verification input source",
        ["Use edit-tab outputs", "Upload output PNG files"],
        horizontal=True,
    )

    blender_image_bytes = None
    output_images = []

    if source_mode == "Use edit-tab outputs":
        edit_result, output_images = get_output_images_from_edit_results()
        if edit_result is not None:
            blender_image_bytes = edit_result["source_bytes"]
    else:
        blender_upload = st.file_uploader(
            "Upload Blender reference PNG",
            type=["png"],
            key="verification-blender",
        )
        output_uploads = st.file_uploader(
            "Upload output PNG images",
            type=["png"],
            accept_multiple_files=True,
            key="verification-outputs",
        )

        if blender_upload is not None:
            blender_image_bytes = validate_png_image(blender_upload.getvalue())

        if output_uploads:
            output_images = load_manual_output_images(output_uploads)

    point_source = st.radio(
        "Point source",
        ["Use Blender edge pixels", "Enter marked arm-edge points"],
        horizontal=True,
    )

    point_text = ""
    if point_source == "Enter marked arm-edge points":
        point_text = st.text_area(
            "Marked points",
            value="P1,100,120\nP2,140,160\nP3,180,200",
            help="Use x,y or label,x,y on each line.",
            height=110,
        )

    with st.expander("Verification settings", expanded=True):
        settings_columns = st.columns(5)
        canny_low_threshold = settings_columns[0].number_input(
            "Canny low",
            min_value=0,
            max_value=255,
            value=80,
            step=5,
        )
        canny_high_threshold = settings_columns[1].number_input(
            "Canny high",
            min_value=0,
            max_value=255,
            value=160,
            step=5,
        )
        dilation_pixels = settings_columns[2].number_input(
            "Dilation pixels",
            min_value=0,
            max_value=20,
            value=2,
            step=1,
        )
        equality_tolerance_pixels = settings_columns[3].number_input(
            "Distance tolerance",
            min_value=0.0,
            max_value=50.0,
            value=2.0,
            step=0.5,
        )
        required_match_ratio = settings_columns[4].number_input(
            "Required match ratio",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
        )

        maximum_edge_points = st.number_input(
            "Maximum sampled edge points",
            min_value=100,
            max_value=20000,
            value=3000,
            step=100,
        )

    verify_button_clicked = st.button(
        "Verify Images",
        type="primary",
        disabled=blender_image_bytes is None or not output_images,
    )

    if verify_button_clicked:
        if point_source == "Enter marked arm-edge points":
            points = parse_point_text(point_text)
        else:
            points = []

        verification_results = []

        for output_image in output_images:
            verification_result = verify_output_image(
                blender_image_bytes=blender_image_bytes,
                output_image_bytes=output_image["bytes"],
                points=points,
                point_source=point_source,
                canny_low_threshold=int(canny_low_threshold),
                canny_high_threshold=int(canny_high_threshold),
                dilation_pixels=int(dilation_pixels),
                equality_tolerance_pixels=float(equality_tolerance_pixels),
                required_match_ratio=float(required_match_ratio),
                maximum_edge_points=int(maximum_edge_points),
            )
            verification_result["source_name"] = output_image["name"]
            verification_result["model_name"] = output_image["model_name"]
            verification_result["bytes"] = output_image["bytes"]
            verification_results.append(verification_result)

        st.session_state["verification_results"] = verification_results

    show_verification_results()


def show_verification_results():
    verification_results = st.session_state["verification_results"]
    if not verification_results:
        return

    st.subheader("Verification Results")
    table_rows = []
    verified_items = []
    manifest_rows = []

    for verification_result in verification_results:
        metrics = verification_result["metrics"]
        table_row = {
            "Image": verification_result["source_name"],
            "Model": verification_result["model_name"],
            "Decision": metrics["decision"],
            "Point count": metrics["point_count"],
            "Matched": metrics["matched_point_count"],
            "Match ratio": round(metrics["match_ratio"], 3),
            "Mean diff": round(metrics["mean_difference"], 3),
            "Max diff": round(metrics["maximum_difference"], 3),
        }
        table_rows.append(table_row)

        manifest_row = {
            "source_name": verification_result["source_name"],
            "model_name": verification_result["model_name"],
            "decision": metrics["decision"],
            "point_count": metrics["point_count"],
            "matched_point_count": metrics["matched_point_count"],
            "match_ratio": metrics["match_ratio"],
            "mean_difference": metrics["mean_difference"],
            "maximum_difference": metrics["maximum_difference"],
        }
        manifest_rows.append(manifest_row)

        if metrics["decision"] == "VERIFIED":
            verified_items.append(
                {
                    "file_name": verification_result["source_name"],
                    "bytes": verification_result["bytes"],
                }
            )

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    for verification_result in verification_results:
        metrics = verification_result["metrics"]
        st.markdown(
            f"### {verification_result['source_name']} - {metrics['decision']}"
        )
        columns = st.columns(5)
        columns[0].image(
            verification_result["blender_edge_preview"],
            caption="Blender Canny",
            use_container_width=True,
        )
        columns[1].image(
            verification_result["blender_dilated_preview"],
            caption="Blender 2px Dilated",
            use_container_width=True,
        )
        columns[2].image(
            verification_result["output_edge_preview"],
            caption="Output Canny",
            use_container_width=True,
        )
        columns[3].image(
            verification_result["output_dilated_preview"],
            caption="Output Dilated",
            use_container_width=True,
        )
        columns[4].image(
            verification_result["output_overlay"],
            caption="Distance Check",
            use_container_width=True,
        )

    result_zip = make_results_zip(verified_items, manifest_rows)
    st.download_button(
        "Download Verified Images ZIP",
        data=result_zip,
        file_name="verified_images.zip",
        mime="application/zip",
    )


def main():
    initialize_state()
    show_header()
    api_key = get_api_key()

    edit_tab, verify_tab = st.tabs(["Edit Images", "Verify Images"])

    with edit_tab:
        edit_images_tab(api_key)

    with verify_tab:
        verification_tab()


if __name__ == "__main__":
    main()
