from flask import Flask, jsonify, request
from recommender import VSMRecommender

app = Flask(__name__)
engine = VSMRecommender("sample_catalog.csv")

@app.get("/health")
def health():
    return jsonify({"status": "ok", "catalog_size": len(engine.df)})

@app.get("/items")
def items():
    return jsonify({"items": engine.list_items()})

@app.post("/recommend")
def recommend():
    data = request.get_json(silent=True) or {}
    top_k = int(data.get("top_k", 5))
    if "query" in data and str(data["query"]).strip():
        return jsonify({"mode": "query", "recommendations": engine.recommend_by_query(str(data["query"]), top_k)})
    if "item_id" in data:
        try:
            return jsonify({"mode": "item", "recommendations": engine.recommend_by_item_id(int(data["item_id"]), top_k)})
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
    return jsonify({"error": "Provide either 'query' or 'item_id' in JSON body."}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
