# Dense + Reranker Retrieval
import json
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util, CrossEncoder

# testing
# CORPUS_PATH = "data/sample-corpus.json"
# QUERY_PATH  = "data/sample-rag.json"

CORPUS_PATH = "data/corpus.json"
QUERY_PATH = "data/rag.json"
OUTPUT_PATH = "output/rerankerD.json"

BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "BAAI/bge-reranker-base"

TOP_K_RETRIEVE = 20
TOP_K_FINAL = 10


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print(f"Loading bi-encoder: {BI_ENCODER_MODEL}")
    bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)

    print(f"Loading cross-encoder (reranker): {CROSS_ENCODER_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device=device)
    if device == "cuda":
        cross_encoder.model.half()

    print("Loading data...")
    corpus = load_json(CORPUS_PATH)
    queries = load_json(QUERY_PATH)
    corpus_texts = [doc["body"] for doc in corpus]

    print("Encoding corpus embeddings...")
    corpus_embeds = bi_encoder.encode(
        corpus_texts, convert_to_tensor=True, show_progress_bar=True
    )

    results = []
    for q in tqdm(queries, desc="Dense + Reranker"):
        q_text = q["query"]
        q_emb = bi_encoder.encode(q_text, convert_to_tensor=True)
        dense_scores = util.cos_sim(q_emb, corpus_embeds)[0].cpu().numpy()

        cand_idx = np.argsort(-dense_scores)[:TOP_K_RETRIEVE]

        # Build pairs
        pairs = [[q_text, corpus_texts[i]] for i in cand_idx]
        # Processes pairs, outputs logits
        rerank_scores = cross_encoder.predict(pairs)

        # O(1) lookup
        score_map = {idx: score for idx, score in zip(cand_idx, rerank_scores)}

        # Sort by reranker score
        reranked = [
            x
            for _, x in sorted(zip(rerank_scores, cand_idx), reverse=True)[:TOP_K_FINAL]
        ]

        retrieval_list = [
            {"text": corpus_texts[i][:500], "score": float(score_map[i])}
            for i in reranked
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
