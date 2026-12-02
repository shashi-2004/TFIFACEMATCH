
import cv2
import numpy as np
from insightface.app import FaceAnalysis
import pandas as pd

# Load celebrity embeddings
X = np.load("embeddings/celebrity_embeddings.npy")

# Load celebrity metadata
metadata = pd.read_csv("embeddings/celebrity_metadata.csv")

# print("Embeddings shape:", X.shape)
# print("Metadata shape:", metadata.shape)

# Initialize InsightFace once
face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

face_app.prepare(ctx_id=-1, det_size=(640, 640))


def extract_query_embedding(image_path):

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read uploaded image.")

    # Detect faces
    faces = face_app.get(image)

    if len(faces) == 0:
        raise ValueError("No face detected. Try another image.")

    # Select the largest detected face
    face = max(
        faces,
        key=lambda f: (
            (f.bbox[2] - f.bbox[0]) *
            (f.bbox[3] - f.bbox[1])
        )
    )

    # Extract normalized ArcFace embedding
    embedding = np.asarray(
        face.normed_embedding,
        dtype=np.float32
    )

    # Normalize for cosine similarity
    embedding = embedding / np.linalg.norm(embedding)

    return embedding




def find_celebrity_matches(image_path, top_k=5):

    query_embedding = extract_query_embedding(image_path)

    # Compare query embedding against all stored embeddings
    similarities = X @ query_embedding

    results = metadata.copy()
    results["similarity"] = similarities

    # Calculate three scores for every celebrity
    actor_scores = (
        results.groupby("actor")["similarity"]
        .agg(
            mean_similarity="mean",
            max_similarity="max",
            top5_mean=lambda scores: scores.nlargest(5).mean(),
            image_count="count"
        )
        .sort_values("top5_mean", ascending=False)
    )

    return actor_scores.head(top_k)
