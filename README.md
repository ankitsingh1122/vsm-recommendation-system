# Vector Space Modeling for Recommendation System

Content-based recommendation engine leveraging **Vector Space Modeling (VSM)** and **TF-IDF vectorization** on item metadata, with similarity scoring and ranking served through structured **Flask REST API** endpoints.

## Key Features
- **TF-IDF Vectorization:** Converts textual item metadata into high-dimensional sparse feature vectors.
- **Similarity Scoring & Ranking:** Ranks and recommends relevant items based on vector-space similarity to user input attributes.
- **Flask REST API:** Serves recommendation results through clean JSON API endpoints.

## Tech Stack
Python | Flask | Pandas | Scikit-learn | TF-IDF | Jupyter Notebook

## Planned Project Structure
- app.py — Flask REST API server
- recommender.py — TF-IDF vectorization & similarity ranking
- notebooks/ — Exploratory analysis & model prototyping
- requirements.txt

## Setup
Install dependencies from requirements.txt and start the API server with python app.py.
