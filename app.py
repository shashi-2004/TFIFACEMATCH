
import streamlit as st
import pandas as pd
import tempfile
import os
import io

from pathlib import Path
from PIL import Image, ImageOps

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Tollywood LookAlike",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101014;
    color: white;
}

header {
    background-color: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    text-align: center;
    padding: 30px 10px;
}

.hero h1 {
    font-size: 45px;
    font-weight: 800;
    color: #F5C451;
    margin-bottom: 10px;
}

.hero p {
    color: #B8B8C2;
    font-size: 17px;
}

.upload-box {
    background-color: #1C1C25;
    border: 1px solid #393946;
    border-radius: 15px;
    padding: 25px;
    margin-top: 15px;
}

.result-card {
    background-color: #20202A;
    border: 1px solid #393946;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

.actor-name {
    color: #FFFFFF;
    font-size: 20px;
    font-weight: 700;
}

.actor-score {
    color: #F5C451;
    font-size: 24px;
    font-weight: 800;
}

.small-text {
    color: #A5A5B0;
    font-size: 13px;
}

div.stButton > button {
    background-color: #F5C451;
    color: #151515;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #FFD66B;
    color: black;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }

    .hero h1 {
        font-size: 30px;
    }

    .hero p {
        font-size: 14px;
    }
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# LOAD MATCHING ENGINE
# -----------------------------------

@st.cache_resource
def load_matcher():
    from src.matcher import find_celebrity_matches
    return find_celebrity_matches


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown("""
<div class="hero">
    <h1>🎬 Tollywood LookAlike</h1>
    <p>
        Discover which Tollywood celebrity resembles you.
        Upload your photo and let AI find your closest matches!
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# -----------------------------------
# IMAGE UPLOAD SECTION
# -----------------------------------

left, right = st.columns([1, 1], gap="large")

uploaded_file = None
uploaded_bytes = None
processed_image = None

with left:

    st.subheader("📸 Upload Your Photo")

    uploaded_file = st.file_uploader(
        "Choose your face image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image with your face visible.",
        key="face_image_uploader"
    )

    if uploaded_file is not None:

        try:

            # Read uploaded image bytes once
            uploaded_bytes = uploaded_file.getvalue()

            st.write(
                f"File size: {len(uploaded_bytes) / 1024:.2f} KB"
            )

            # Open image
            processed_image = Image.open(
                io.BytesIO(uploaded_bytes)
            )

            # Correct mobile camera orientation
            processed_image = ImageOps.exif_transpose(
                processed_image
            ).convert("RGB")

            # Display uploaded image
            st.image(
                processed_image,
                caption="Your uploaded photo",
                width=350
            )

            st.success("Image uploaded successfully!")

        except Exception as e:

            st.error(f"Unable to read image: {str(e)}")

            uploaded_file = None
            uploaded_bytes = None
            processed_image = None

    else:

        st.info(
            "Upload an image to discover your Tollywood lookalike."
        )


with right:

    st.subheader("✨ How It Works")

    st.markdown("""
    <div class="upload-box">

    **01 — Face Detection**

    InsightFace detects the face in your photograph.

    <br>

    **02 — Feature Extraction**

    ArcFace generates a 512-dimensional face embedding.

    <br>

    **03 — Similarity Matching**

    Your embedding is compared against our celebrity database.

    <br>

    **04 — Top Matches**

    Get your closest Tollywood celebrity matches.

    </div>
    """, unsafe_allow_html=True)


st.divider()


# -----------------------------------
# PREDICTION
# -----------------------------------

st.subheader("🚀 Find Your Celebrity Lookalike")

if processed_image is not None:

    if st.button(
        "Find My Tollywood Lookalike",
        key="predict_button"
    ):

        temp_path = None

        try:

            with st.spinner(
                "Analyzing your face and finding celebrity matches..."
            ):

                # Save normalized image temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".jpg"
                ) as temp_file:

                    processed_image.save(
                        temp_file,
                        format="JPEG",
                        quality=95
                    )

                    temp_path = temp_file.name

                # Load existing matching function
                find_celebrity_matches = load_matcher()

                # Get top 5 celebrity matches
                results = find_celebrity_matches(
                    temp_path,
                    top_k=5
                )

                if results is None or results.empty:

                    st.warning(
                        "No matching faces found. Try another image."
                    )

                else:

                    # Prepare results
                    results = results.copy()

                    results.index.name = "actor"

                    results = results.reset_index()

                    # Select preferred similarity metric
                    if "top5_mean" in results.columns:
                        score_column = "top5_mean"

                    elif "mean_similarity" in results.columns:
                        score_column = "mean_similarity"

                    else:
                        score_column = "mean"

                    # Sort results
                    results = results.sort_values(
                        by=score_column,
                        ascending=False
                    ).head(5).reset_index(drop=True)

                    st.session_state["results"] = results

                    st.session_state["score_column"] = score_column

        except Exception as e:

            st.error(f"Prediction failed: {str(e)}")

        finally:

            if temp_path and os.path.exists(temp_path):

                os.remove(temp_path)


else:

    st.info("Please upload a photo before starting prediction.")


# -----------------------------------
# DISPLAY TOP 3 CELEBRITY MATCHES
# -----------------------------------

if "results" in st.session_state:

    results = st.session_state["results"].head(3)

    st.divider()

    st.markdown(
        "<h2 style='text-align:center;color:#F5C451;'>"
        "⭐ Your Tollywood Lookalikes"
        "</h2>",
        unsafe_allow_html=True
    )

    DATASET_DIR = (
        Path(__file__).resolve().parent
        / "dataset"
        / "south-indian-celebrity-dataset"
    )

    cols = st.columns(3)

    for index, (_, row) in enumerate(results.iterrows()):

        actor = str(row["actor"]).strip().lower()

        actor_name = actor.replace("_", " ").title()

        actor_folder = DATASET_DIR / actor

        with cols[index]:

            if actor_folder.exists():

                images = sorted([
                    p for p in actor_folder.iterdir()
                    if p.suffix.lower() in [
                        ".jpg", ".jpeg", ".png"
                    ]
                ])

                if images:

                    st.image(
                        str(images[0]),
                        use_container_width=True
                    )

                else:

                    st.warning("No images found.")

            else:

                st.warning(f"Folder not found: {actor}")

            st.markdown(
                f"### {['🥇', '🥈', '🥉'][index]} {actor_name}"
            )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#888; padding:15px;">

    <b style="color:#F5C451;">Tollywood LookAlike</b>

    <br>

    AI-powered Celebrity Facial Similarity Project

    <br>

    Built with Python · Streamlit · InsightFace · ArcFace

</div>
""", unsafe_allow_html=True)
