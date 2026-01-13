# Dense Vector (Semantic) Retrieval
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

# testing
# CORPUS_PATH = "data/sample-corpus.json"
# QUERY_PATH = "data/sample-rag.json"

CORPUS_PATH = "data/corpus.json"
QUERY_PATH = "data/rag.json"

OUTPUT_PATH = "output/rankerB.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 10


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Loading data...")
    corpus = load_json(CORPUS_PATH)
    queries = load_json(QUERY_PATH)

    corpus_texts = [doc["body"] for doc in corpus]

    print("Encoding corpus embeddings...")
    corpus_embeddings = model.encode(
        corpus_texts, convert_to_tensor=True, show_progress_bar=True
    )

    results = []
    for q in tqdm(queries, desc="Running Dense Retrieval"):
        query_text = q["query"]
        query_embedding = model.encode(query_text, convert_to_tensor=True)
        # per-query embedding is O(1) lookup
        scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
        top_results = np.argsort(-scores.cpu().numpy())[:TOP_K]

        retrieval_list = [
            {"text": corpus[idx]["body"][:500], "score": float(scores[idx])}
            for idx in top_results
        ]
        gold_list = []
        if "evidence_list" in q and q["evidence_list"]:
            for g in q["evidence_list"]:
                if isinstance(g, dict):
                    gold_list.append(
                        {
                            "title": g.get("title", ""),
                            "author": g.get("author", ""),
                            "url": g.get("url", ""),
                            "source": g.get("source", ""),
                            "category": g.get("category", ""),
                            "published_at": g.get("published_at", ""),
                            "fact": g.get("fact", ""),
                        }
                    )
        else:
            gold_list.append({"fact": q["answer"]})

        results.append(
            {
                "query": q["query"],
                "answer": q["answer"],
                "question_type": q["question_type"],
                "retrieval_list": retrieval_list,
                "gold_list": gold_list,
            }
        )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} queries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
