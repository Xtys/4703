# rankerE — Dense Retriever (BGE-base-en-v1.5)

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import os

DATA_PATH = "data/corpus.json"
QUERY_PATH = "data/rag.json"
OUTPUT_PATH = "output/rankerE.json"

TOP_K = 10


def main():
    # Load corpus
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Handle both possible field names: 'text' or 'body'
    docs = [d.get("text", d.get("body", "")) for d in corpus]
    doc_titles = [d.get("title", "") for d in corpus]

    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    print("Loading dense retriever: BAAI/bge-base-en-v1.5")
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    print(f"Encoding {len(docs)} documents...")
    doc_embs = model.encode(
        docs, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
    )

    results = []
    for q in tqdm(queries, desc="Ranking queries"):
        q_text = q["query"]
        q_type = q["question_type"]
        q_answer = q["answer"]

        q_emb = model.encode([q_text], convert_to_numpy=True, normalize_embeddings=True)
        scores = cosine_similarity(q_emb, doc_embs)[0]

        # top-K
        top_idx = np.argsort(scores)[::-1][:TOP_K]
        retrieval_list = [
            {"text": docs[i], "score": float(scores[i]), "title": doc_titles[i]}
            for i in top_idx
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
            gold_list.append({"fact": q_answer})

        result_entry = {
            "query": q_text,
            "answer": q_answer,
            "question_type": q_type,
            "retrieval_list": retrieval_list,
            "gold_list": gold_list,
        }
        results.append(result_entry)

    os.makedirs("output", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved retrieval results: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
