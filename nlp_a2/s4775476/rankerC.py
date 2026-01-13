# Hybrid sparse and dense retrieval
import json, numpy as np
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util

# testing
# CORPUS = "data/sample-corpus.json"
# QUERIES = "data/sample-rag.json"

CORPUS = "data/corpus.json"
QUERIES = "data/rag.json"
OUT = "output/rankerC.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K, ALPHA = 10, 0.5


def load_json(p):
    return json.load(open(p, "r", encoding="utf-8"))


def z(x):
    x = np.array(x, dtype=float)
    mu, sd = x.mean(), (x.std() + 1e-9)
    return (x - mu) / sd


def main():
    corpus = load_json(CORPUS)
    queries = load_json(QUERIES)

    bm25 = BM25Okapi([d["body"].split() for d in corpus])
    model = SentenceTransformer(MODEL)
    emb_docs = model.encode([d["body"] for d in corpus], convert_to_tensor=True)

    # Pre-encode all queries (batch efficiency)
    all_queries = [q["query"] for q in queries]
    all_q_embs = model.encode(all_queries, convert_to_tensor=True, batch_size=32)

    results = []
    for idx, q in enumerate(tqdm(queries, desc="Hybrid (BM25 + Dense)")):
        # BM25
        bm25_scores = bm25.get_scores(q["query"].split())
        # Dense
        q_emb = all_q_embs[idx]
        dense_scores = util.cos_sim(q_emb, emb_docs)[0].cpu().numpy()

        # Normalize & fuse
        s_b = z(bm25_scores)
        s_d = z(dense_scores)
        query_len = len(q["query"].split())
        alpha = 0.7 if query_len < 5 else 0.3  # use BM25 for shorter queries
        fused = ALPHA * s_b + (1 - ALPHA) * s_d

        top = np.argsort(-fused)[:TOP_K]
        retrieval_list = [
            {"text": corpus[i]["body"][:500], "score": float(fused[i])} for i in top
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
    json.dump(results, open(OUT, "w", encoding="utf-8"), indent=2)
    print(f"Saved {len(results)} queries to {OUT}")


if __name__ == "__main__":
    main()
