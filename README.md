# 🎬 TFIFACEMATCH – Tollywood Celebrity Look-Alike Recognition

<p align="center">
  <strong>Discover Which Tollywood Celebrity Looks Like You!</strong>
</p>

<p align="center">
  An AI-powered facial similarity application that uses Computer Vision, Deep Learning, and Face Recognition to find your closest Tollywood celebrity look-alikes.
</p>

<p align="center">
  <a href="https://tfifacematch.streamlit.app/">
    <strong>🚀 Try the Live Application</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/shashi-2004/TFIFACEMATCH">
    <strong>💻 GitHub Repository</strong>
  </a>
</p>

---

## 📌 Overview

**TFIFACEMATCH (Tollywood LookAlike)** is an AI-powered facial similarity recognition application that identifies which Tollywood celebrities resemble a user based on their facial features.

The application allows users to upload their photographs and uses the **InsightFace framework with the ArcFace face-recognition model** to detect faces and extract numerical facial representations called embeddings.

These embeddings are compared against a precomputed celebrity facial embedding database using cosine similarity to identify the closest matches.

The application displays the **Top 3 celebrity look-alikes**, providing users with an interactive and entertaining AI-powered experience.

Unlike traditional image classification systems, this application uses facial feature embeddings and similarity-based matching rather than assigning an image to a predefined classification label.

### 🌐 Live Demo

**Try the application here:**

👉 https://tfifacematch.streamlit.app/

The application is publicly accessible, with an average of approximately 5 daily users exploring their Tollywood celebrity look-alikes.

---

## ✨ Features

- **Face Detection:** Automatically detects faces in uploaded photographs using InsightFace.
- **Facial Feature Extraction:** Generates 512-dimensional facial embeddings using the ArcFace model.
- **Celebrity Face Database:** Compares uploaded faces against a preprocessed South Indian celebrity dataset.
- **Similarity-Based Matching:** Uses cosine similarity to identify visually similar facial representations.
- **Top 3 Celebrity Results:** Displays the three closest celebrity matches.
- **Multiple Image Support:** Uses multiple reference images per celebrity to improve matching coverage.
- **Mobile-Friendly Uploads:** Supports JPG, JPEG, and PNG images, including correction of mobile camera orientation using EXIF metadata.
- **Interactive Interface:** Provides a clean, responsive interface built with Streamlit.
- **Docker Support:** Containerized application for consistent deployment across environments.
- **Efficient Processing:** Precomputed celebrity embeddings eliminate the need to extract celebrity embeddings during every prediction.

---

## 🖥️ Application Preview

Try the live application:

**[TFIFACEMATCH – Live Application](https://tfifacematch.streamlit.app/)**

### How the application works

1. Upload a clear photograph containing your face.
2. Click **Find My Tollywood Lookalike**.
3. The application detects your face and extracts its facial embedding.
4. Your embedding is compared against the celebrity database.
5. Explore your Top 3 Tollywood celebrity matches!

---

## 🧠 Technology Behind the Application

The application uses a facial embedding-based similarity matching approach.

### 1. Face Detection – InsightFace

The first step is detecting faces in the uploaded photograph.

The application uses the InsightFace framework with the `buffalo_l` model.

```python
from insightface.app import FaceAnalysis

face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

face_app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)
```

**What happens here?**

- Initializes the pretrained InsightFace model.
- Configures CPU-based inference using ONNX Runtime.
- Prepares the face detection and recognition pipeline.
- Detects facial regions from the input image.

If multiple faces are detected, the application selects the largest detected face based on its bounding-box area.

This helps prioritize the primary face in the uploaded photograph.

### 2. Facial Feature Extraction – ArcFace

After detecting the face, the application extracts its facial representation using ArcFace.

ArcFace generates a **512-dimensional embedding vector** representing the facial characteristics learned by the recognition model.

For example:

```python
embedding = np.asarray(
    face.normed_embedding,
    dtype=np.float32
)
```

The resulting embedding represents the face as a numerical feature vector rather than raw image pixels.

Each celebrity image in the reference dataset has its own corresponding facial embedding.

This allows the system to compare facial representations mathematically.

### 3. Embedding Normalization

Before similarity calculation, the query embedding is normalized.

```python
embedding = embedding / np.linalg.norm(embedding)
```

Normalization ensures that the embedding has unit length.

This makes dot-product comparison equivalent to cosine similarity when both vectors are normalized.

### 4. Celebrity Similarity Matching

Once the user's facial embedding is generated, it is compared against all precomputed celebrity embeddings.

The application uses vectorized NumPy operations:

```python
similarities = X @ query_embedding
```

Here:

- `X` represents the celebrity embedding matrix.
- `query_embedding` represents the uploaded user's facial embedding.
- `similarities` contains the similarity values for the celebrity reference images.

**Cosine Similarity:**

For two normalized vectors, cosine similarity is calculated as:

\[
\text{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Since the vectors are normalized:

\[
\text{Similarity}(A,B)=A\cdot B
\]

Higher similarity indicates a closer match in the embedding space. It should not be interpreted as a probability that two people are the same person.

### 5. Celebrity-Level Ranking

A celebrity can have multiple reference images in the database.

Instead of selecting a celebrity based on only one image, the application calculates multiple similarity statistics for each celebrity:

- **Mean Similarity:** Average similarity across all available reference images.
- **Maximum Similarity:** Highest similarity among the reference images.
- **Top-5 Mean Similarity:** Average similarity of the five highest-scoring reference images.
- **Image Count:** Number of reference images available for that celebrity.

The application ranks celebrities using the Top-5 Mean Similarity.

```python
actor_scores = (
    results.groupby("actor")["similarity"]
    .agg(
        mean_similarity="mean",
        max_similarity="max",
        top5_mean=lambda scores: scores.nlargest(5).mean(),
        image_count="count"
    )
    .sort_values(
        "top5_mean",
        ascending=False
    )
)
```

This approach helps reduce dependence on a single reference photograph.

Finally, the application displays the three highest-ranked celebrity matches.

---

## 📊 Dataset Information

The project uses the **South Indian Celebrity Dataset**.

| Dataset Information | Details |
|---|---|
| Dataset | South Indian Celebrity Dataset |
| Number of Celebrities | 24 |
| Total Images | 779 |
| Generated Face Embeddings | 770 |
| Embedding Dimensions | 512 |
| Recognition Model | ArcFace |
| Face Analysis Framework | InsightFace |

### Dataset Processing

The dataset contains photographs of South Indian celebrities.

The following preprocessing workflow was performed:

1. Organized celebrity photographs into individual celebrity folders.
2. Processed images using the InsightFace face-analysis pipeline.
3. Detected faces in the available photographs.
4. Extracted 512-dimensional facial embeddings.
5. Stored the generated embeddings in NumPy format.
6. Maintained corresponding celebrity metadata in CSV format.

Out of 779 images, 770 facial embeddings were generated successfully. Images without a detectable face were excluded from the embedding database.

### Generated Files

**`celebrity_embeddings.npy`**

Stores the precomputed facial embedding vectors used during similarity matching.

**`celebrity_metadata.csv`**

Stores the corresponding celebrity information used to associate each embedding with its celebrity.

Precomputing these embeddings avoids repeatedly processing the entire celebrity image dataset for every user request.

### Dataset Attribution

The original dataset is available on Kaggle:

https://www.kaggle.com/datasets/gunarakulangr/south-indian-celebrity-dataset

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0).

Please refer to `DATASET_ATTRIBUTION.md` for attribution and usage details.

---

## 🏗️ Project Architecture

The application follows a modular architecture that separates the user interface, facial matching logic, celebrity dataset, and precomputed embeddings.

```text
TFIFACEMATCH/
│
├── app.py
│   └── Streamlit application and user interface
│
├── src/
│   └── matcher.py
│       └── Face detection, embedding extraction,
│           similarity calculation and celebrity ranking
│
├── dataset/
│   └── south-indian-celebrity-dataset/
│       ├── celebrity_1/
│       ├── celebrity_2/
│       └── ...
│
├── embeddings/
│   ├── celebrity_embeddings.npy
│   └── celebrity_metadata.csv
│
├── notebooks/
│   └── Data exploration and experimentation
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── packages.txt
├── DATASET_ATTRIBUTION.md
└── README.md
```

### Workflow Architecture

```text
           USER
            |
            v
      Upload Photograph
            |
            v
       Image Processing
    (PIL + EXIF Correction)
            |
            v
       Face Detection
         InsightFace
            |
            v
     Select Largest Face
            |
            v
    ArcFace Embedding
       512 Dimensions
            |
            v
      Normalize Vector
            |
            v
   Compare With Celebrity
      Embedding Database
            |
            v
     Cosine Similarity
            |
            v
    Celebrity-Level Ranking
       (Top-5 Mean)
            |
            v
       Select Top 3
            |
            v
    Display Celebrity Matches
```

---

## ⚙️ Installation and Setup

Follow these instructions to run the project locally.

### Prerequisites

Make sure the following tools are installed:

- Python 3.10 or later (the Docker configuration uses Python 3.12).
- Git.
- pip.
- Docker (optional, for containerized deployment).

### 1. Clone the Repository

```bash
git clone https://github.com/shashi-2004/TFIFACEMATCH.git

cd TFIFACEMATCH
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

The project dependencies include:

| Library | Purpose |
|---|---|
| Streamlit | Interactive web application |
| InsightFace | Face detection and recognition |
| ONNX Runtime | Model inference |
| OpenCV | Image processing |
| NumPy | Embedding operations and similarity calculations |
| Pandas | Celebrity metadata and ranking |
| Pillow | Image loading and preprocessing |

### 4. Verify Project Files

Ensure the following files are available:

```text
embeddings/
    celebrity_embeddings.npy
    celebrity_metadata.csv

src/
    matcher.py

dataset/
    south-indian-celebrity-dataset/
```

The application requires the precomputed embedding files and the corresponding celebrity images.

If these files are not included in your downloaded copy, obtain them from the repository or generate the embeddings using the project's preprocessing workflow.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 🐳 Docker Deployment

The project includes a Dockerfile to containerize the application and simplify deployment.

The Docker configuration uses:

- Python 3.12 Slim as the base image.
- Required Linux system dependencies.
- Python application dependencies.
- Streamlit 1.50.0.
- Port 8501 for application access.

### 1. Build the Docker Image

```bash
docker build -t tfifacematch .
```

### 2. Run the Container

```bash
docker run -d \
  --name tfifacematch \
  -p 8501:8501 \
  tfifacematch
```

For Windows Command Prompt:

```cmd
docker run -d --name tfifacematch -p 8501:8501 tfifacematch
```

### 3. Access the Application

Open:

```text
http://localhost:8501
```

### 4. Useful Docker Commands

Check running containers:

```bash
docker ps
```

View application logs:

```bash
docker logs tfifacematch
```

Stop the container:

```bash
docker stop tfifacematch
```

Remove the container:

```bash
docker rm tfifacematch
```

---

## 🔒 Image Processing and Privacy

User-uploaded photographs are processed to generate facial embeddings for similarity matching.

The application:

1. Reads the uploaded image through Streamlit.
2. Corrects image orientation when required.
3. Converts the image into RGB format.
4. Temporarily saves the processed image for the matching engine.
5. Performs face detection and embedding extraction.
6. Deletes the temporary image file after prediction.

The application code does not permanently save uploaded photographs to the project's celebrity dataset or embedding database.

However, uploads are processed by the hosted application server. Users should avoid uploading sensitive or private photographs. Hosting infrastructure and platform-level data handling are subject to the hosting provider's policies.

---

## 🚀 Deployment

The application is publicly deployed using Streamlit Community Cloud.

**Live Application:**

https://tfifacematch.streamlit.app/

The deployment makes the application accessible through a browser without requiring users to install Python, configure dependencies, or run Docker locally.

---

## 🎯 Key Learning Outcomes

Building this project provided practical experience in:

- Understanding Computer Vision and face-recognition workflows.
- Working with pretrained deep-learning models.
- Extracting and processing high-dimensional facial embeddings.
- Understanding ArcFace-based facial representations.
- Implementing cosine similarity for vector comparison.
- Performing efficient vectorized operations using NumPy.
- Grouping and ranking similarity results using Pandas.
- Building interactive applications using Streamlit.
- Handling uploaded images and mobile image orientation.
- Managing datasets and precomputed embedding files.
- Containerizing Python applications using Docker.
- Deploying an AI-powered application for public access.

---

## 🔮 Future Enhancements

Potential improvements for future versions include:

- **Expanded Celebrity Database:** Add more Tollywood and South Indian celebrities.
- **Improved Matching:** Experiment with different similarity aggregation strategies.
- **Multiple Face Support:** Allow users to compare multiple faces in one photograph.
- **Performance Optimization:** Improve inference speed and resource utilization.
- **Enhanced Results:** Display similarity scores and additional celebrity information with appropriate interpretation.
- **Analytics Dashboard:** Track application usage and user engagement.
- **Improved User Experience:** Add more interactive features and richer result presentation.

---

## ⚠️ Disclaimer

TFIFACEMATCH is an experimental AI-powered entertainment application developed for educational and demonstration purposes.

The results represent facial similarity in the model's embedding space and do not establish identity, family relationships, or actual resemblance in an objective sense.

The application is not intended for identity verification, authentication, surveillance, or any high-stakes decision-making.

Celebrity images and datasets remain subject to their respective attribution and licensing conditions.

---

## 👨‍💻 Author

**Shashi Varma**

B.Tech – Computer Science and Engineering

- **GitHub:** https://github.com/shashi-2004
- **LinkedIn:** https://www.linkedin.com/in/shashi-varma/
- **Live Project:** https://tfifacematch.streamlit.app/

---

<p align="center">
  <strong>🎬 Discover Your Tollywood Look-Alike!</strong>
  <br/>
  Built with Python, Streamlit, InsightFace, ArcFace and Computer Vision.
</p>
