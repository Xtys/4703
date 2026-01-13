---

---

---
Student ID: 47754766

---
# 1. Overview
- Stage 1 focuses on multiple retrieval ranking. 
- Stage 2 integrate top-ranked contexts into large language models (LLMs) to generate and evaluate concise answers (output).

The project uses models as follows:
- **Falcon-7B-Instruct**
- **Dolphin-2.6-Mistral-7B**
- **Qwen2-7B-Instruct**
- **Mistral-7B-Instruct-v0.3**

All results are saved as **JSON** files and can be found in the `/output/` directory.

---

# 2. Environments setup
- Python 3.12+  
- pip  
- GPU (a100 or stronger)

## Install dependencies: 
```
pip install -r requirements.txt

```

Note: Make sure that there is `data folder` contains (rag.json / corpus.json) 

---
# 3. How to Run

#### Stage 1
To run Retrieval/reranker:
```
python rankerX.py | X => rankers A-F (6rankers)
```

Expected Output:
```
rankerX.json | X => rankers A-F (6rankers)
```

Retrieval evaluation:
```
python eval_ranker.py output/rankerX.json | X => A-F

Example metrics:
Hits@10: 0.1000 
Hits@4:  0.1000 
MAP@10:  0.1000 
MRR@10:  0.1000 
NDCG@10: 0.1000 
```

After evaluation select two best ranker/reranker.json for RAG generation (Stage 2).
Suggestion: you can use Tmux to run passively in the background
#### Stage 2 
RAG Generation
Steps: 
1. Ensure GPU (a100 or more power)
2. ensure `output folder` contain the two best  ranker/reranker.json 
3. run rag scripts (1~2 hours per rag+ranker ):
```
Existing llm files_name.py:
rag_stage2_falcon3.py
rag_stage2_mistral3.py
rag_stage2_owen.py
rag_stage2_dolphin.py

To run example:
python rag_stage2_dolphin.py

```

After run all 4 rag + 2rankers, we should have 8 JSON output files.

Expected Output:
```
rag_run_rankerE_dolphin-2.6-mistral-7b.json
rag_run_rankerE_Falcon-7B-Instruct.json
rag_run_rankerE_Mistral-7B-Instruct-v0.3.json
rag_run_rankerE_Qwen2-7B-Instruct.json
rag_run_rankerF_dolphin-2.6-mistral-7b.json
rag_run_rankerF_Falcon-7B-Instruct.json
rag_run_rankerF_Mistral-7B-Instruct-v0.3.json
rag_run_rankerF_Qwen2-7B-Instruct.json

```

Rag evaluation:
```
Example run eval:
python eval_rag.py output/rag_run_rankerF_Falcon-7B-Instruct.json


```

Expected Output:
```
100%|███████████████████████████████████████████████████████████████| 2255/2255 [00:00<00:00, 16421.58it/s]
Question Type: inference_query
 Precision: 0.23
 Recall: 0.82
 F1 Score: 0.31
 ROUGE-L: 0.35

Question Type: comparison_query
 Precision: 0.01
 Recall: 0.41
 F1 Score: 0.02
 ROUGE-L: 0.02

Question Type: temporal_query
 Precision: 0.03
 Recall: 0.60
 F1 Score: 0.04
 ROUGE-L: 0.04

Overall Metrics:
 Precision: 0.09
 Recall: 0.61
 F1 Score: 0.13
 ROUGE-L: 0.14
```

---
# 4. Environment Changes
- GPU Monitoring: Run `nvidia-smi`
- Added `rouge_score` this is handled by requirement.txt 
---