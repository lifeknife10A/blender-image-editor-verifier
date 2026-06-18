# Blender Image Editor and Verifier

This is a Streamlit app for two image workflow steps:

1. Edit Blender render PNG images with three fal endpoints.
2. Verify output images by comparing Canny edge distances against the Blender reference.

## Models Used

- `fal-ai/nano-banana-pro/edit`
- `openai/gpt-image-2/edit`
- `fal-ai/qwen-image-2/pro/edit`

Each image makes three API calls.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push these files to a GitHub repository.
2. Go to Streamlit Community Cloud.
3. Choose the repository.
4. Set the main file path as `app.py`.
5. Deploy.

The fal.ai API key is entered inside the app as a password field. It is not saved
to the repository.

## Verification Logic

The app:

1. Computes Canny edges on the Blender image.
2. Dilates the edge mask by the selected number of pixels.
3. Computes point-to-edge distances.
4. Repeats the same process for each output image.
5. Verifies an output when the required ratio of points has matching distances.

You can verify using all Blender edge pixels or manually typed arm-edge points in
`x,y` or `label,x,y` format.
