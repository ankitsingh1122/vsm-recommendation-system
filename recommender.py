from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class VSMRecommender:
    def __init__(self, csv_path="sample_catalog.csv"):
        self.df = pd.read_csv(Path(csv_path))
        self.df["combined_features"] = (
            self.df["title"].fillna("") + " " + self.df["category"].fillna("") + " "
            + self.df["tags"].fillna("") + " " + self.df["description"].fillna("")
        )
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_features"])

    def list_items(self):
        return self.df[["item_id", "title", "category", "tags"]].to_dict(orient="records")

    def recommend_by_query(self, query: str, top_k: int = 5):
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        ranked = scores.argsort()[::-1][:top_k]
        return [
            {"item_id": int(self.df.iloc[int(i)]["item_id"]), "title": self.df.iloc[int(i)]["title"],
             "category": self.df.iloc[int(i)]["category"], "similarity_score": round(float(scores[i]), 4)}
            for i in ranked
        ]

    def recommend_by_item_id(self, item_id: int, top_k: int = 5):
        matches = self.df.index[self.df["item_id"] == item_id].tolist()
        if not matches:
            raise KeyError(f"Item ID {item_id} not found.")
        idx = matches[0]
        scores = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        scores[idx] = -1.0
        ranked = scores.argsort()[::-1][:top_k]
        return [
            {"item_id": int(self.df.iloc[int(i)]["item_id"]), "title": self.df.iloc[int(i)]["title"],
             "category": self.df.iloc[int(i)]["category"], "similarity_score": round(float(scores[i]), 4)}
            for i in ranked
        ]
