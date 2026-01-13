# BM25 baseline retrieval
import json
from rank_bm25 import BM25Okapi
from tqdm import tqdm

# testing
# CORPUS_PATH = "data/sample-corpus.json"
# QUERY_PATH = "data/sample-rag.json"

CORPUS_PATH = "data/corpus.json"
QUERY_PATH = "data/rag.json"
OUTPUT_PATH = "output/rankerA.json"
TOP_K = 10


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    corpus = load_json(CORPUS_PATH)
    queries = load_json(QUERY_PATH)

    # Tokenize document
    tokenized_docs = [doc["body"].split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_docs)

    results = []
    for q in tqdm(queries, desc="Running BM25"):
        query_tokens = q["query"].split()
        scores = bm25.get_scores(query_tokens)

        # descending score
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:TOP_K]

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

        result = {
            "query": q["query"],
            "answer": q["answer"],
            "question_type": q["question_type"],
            "retrieval_list": [
                {"text": corpus[idx]["body"][:500], "score": float(score)}
                for idx, score in ranked
            ],
            "gold_list": gold_list,
        }
        results.append(result)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} queries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
