# rankerF — Dense Retriever using E5-base-v2

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import os

DATA_PATH = "data/corpus.json"
QUERY_PATH = "data/rag.json"
OUTPUT_PATH = "output/rankerF.json"

TOP_K = 10


def main():
    # Load corpus
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Use either "text" or "body" field for content
    docs = [d.get("text", d.get("body", "")) for d in corpus]
    titles = [d.get("title", "") for d in corpus]

    # Load queries
    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    print("Loading dense retriever: intfloat/e5-base-v2")
    model = SentenceTransformer("intfloat/e5-base-v2")

    print(f"Encoding {len(docs)} documents...")
    doc_embs = model.encode(
        docs, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
    )

    results = []
    for q in tqdm(queries, desc="Ranking queries"):
        q_text = q["query"]
        q_type = q["question_type"]
        q_answer = q["answer"]

        # Instruction-style prompt (improves retrieval for E5)
        q_emb = model.encode(
            [f"query: {q_text}"], convert_to_numpy=True, normalize_embeddings=True
        )

        scores = cosine_similarity(q_emb, doc_embs)[0]
        top_idx = np.argsort(scores)[::-1][:TOP_K]

        retrieval_list = [
            {"text": docs[i], "score": float(scores[i]), "title": titles[i]}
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
        results.append(
            {
                "query": q_text,
                "answer": q_answer,
                "question_type": q_type,
                "retrieval_list": retrieval_list,
                "gold_list": gold_list,
            }
        )

    os.makedirs("output", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved retrieval results: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
