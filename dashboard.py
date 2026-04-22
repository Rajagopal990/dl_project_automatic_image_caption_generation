import streamlit as st
import torch
from PIL import Image

from main import create_demo_image, load_pipeline, run_caption_pipeline


st.set_page_config(
    page_title="Auto Image Caption Dashboard",
    page_icon="AI",
    layout="wide",
)


@st.cache_resource
def get_pipeline(device):
    return load_pipeline(device=device)[0]


def metric_label_block(title, value):
    st.markdown(f"### {title}")
    st.write(value)


def main():
    st.title("Automatic Image Captioning Dashboard")
    st.write("Start the dashboard first, then upload an image to generate a natural caption.")
    st.info(
        "This app now aims to generate a more human-like image description for normal real-world photos."
    )

    with st.sidebar:
        st.header("Controls")
        device = st.selectbox(
            "Device",
            options=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
            index=0,
        )
        use_prompt_engineer = st.toggle("Use prompt engineering", value=True)
        use_demo = st.button("Use demo image")
        st.caption("Launch the app, then upload an image here.")

    source_image = None
    source_name = None

    uploaded_file = st.file_uploader(
        "Upload an image after the dashboard opens",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="The generated caption will be written as a natural sentence instead of a rigid template.",
    )

    if uploaded_file is not None:
        source_image = Image.open(uploaded_file).convert("RGB")
        source_name = uploaded_file.name
    elif use_demo:
        source_path = create_demo_image()
        source_image = Image.open(source_path).convert("RGB")
        source_name = source_path

    if source_image is None:
        st.info("The dashboard is running. Upload an image now, or click 'Use demo image' to continue.")
        return

    st.subheader("Selected Image")
    st.image(source_image, use_container_width=True, caption=source_name)

    if st.button("Generate Caption", type="primary", use_container_width=True):
        with st.spinner("Loading models and generating dashboard output..."):
            pipeline = get_pipeline(device)
            result = run_caption_pipeline(
                source_image,
                pipeline,
                device=device,
                use_prompt_engineer=use_prompt_engineer,
            )

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.subheader("Dashboard Output")
            st.image(
                result["annotated_image"],
                use_container_width=True,
                caption="Captioned output generated in the dashboard",
            )
            st.download_button(
                "Download Output Image",
                data=result["annotated_image_bytes"],
                file_name="dashboard_output.png",
                mime="image/png",
                use_container_width=True,
            )

        with col2:
            st.subheader("Inference Summary")
            semantic = result["semantic_summary"]

            metric_label_block("Final Caption", result["final_caption"])
            metric_label_block("Subject", semantic["subject"])
            metric_label_block("Type", semantic["type"])
            metric_label_block("Environment", semantic["environment"])
            metric_label_block("Action", semantic["action"])
            metric_label_block("Semantic Source", result["semantic_source"])
            metric_label_block("Refined Caption", result["refined_caption"])
            metric_label_block("Raw Caption", result["raw_caption"])
            metric_label_block("Caption Source", result["caption_source"])
            metric_label_block("Refinement Mode", result["refinement_mode"])

            if result["creative_caption"]:
                metric_label_block("Creative Caption", result["creative_caption"])

            st.markdown("### Bounding Box")
            st.code(
                ", ".join(f"{value:.3f}" for value in result["bbox"]),
                language="text",
            )
            st.caption(f"Saved locally as `{result['output_path']}`")


if __name__ == "__main__":
    main()
