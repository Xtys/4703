The 5 page experimental report
– Writeup
* Introduction (1 mark)
* Methodology (2 marks)
* Experiments (3 marks)
* Conclusions (1 mark)
* References (1 mark)
– Other Factors
* Clarity of Writing (2 marks)
* Sufficient number of algorithms compared (4 stage 1 + 2 x 4 LLM
gen) (3 marks)
* Sufficient number of evaluation metrics (2+ from you) (1 mark)
* Proper use of visuals (Tables, Diagrams, Figures, etc. – 3+ from you)
(2 marks)
* Comprehensive compare and contrast analysis (3 marks)
* Format (length) (1 mark)
• Environment (5 marks)
– Complete and working requirements.txt (1 mark)
– All code artefacts (2 marks)
– All intermediate results (2 marks)

# 1. Introduction
This project explores the effectiveness of retrieval and generation models under a Retrieval-Augmented Generation (RAG) framework. The goal is to evaluate how different ranking strategies and large language models (LLMs) influence the quality of generated answers across multiple question types.

The assignment was divided into two main stages:

- **Stage 1 – Retrieval Evaluation**  
    Focused on testing the performance of several rankers (A–F) that retrieve relevant text passages for each query. Models included a baseline BM25 retriever, dense embedding rankers, and a cross-encoder reranker.
    
- **Stage 2 – RAG Evaluation**  
    Extended the pipeline by feeding the top-ranked passages into LLMs (Falcon-7B, Dolphin-2.6-Mistral, Qwen2-7B) to generate concise answers, then compared those answers against gold references using standard text-generation metrics.
    

The dataset contains over 2,000 queries labelled as _inference_, _comparison_, or _temporal_ questions, each paired with gold answers and retrieved context.

Evaluation focused on retrieval quality (Hits@K, MAP, MRR, NDCG) and generation quality (Precision, Recall, F1, and ROUGE-L). All experiments were executed using Python 3, the Hugging Face Transformers library, and PyTorch 2 with GPU acceleration.

# 2. Methodology
This section outlines how the system was built, trained, and evaluated across both stages of the assignment. The work was separated into two main phases: **retrieval evaluation (Stage 1)** and **retrieval-augmented generation (Stage 2)**. Each stage required different model setups and evaluation methods but shared the same dataset.

### **2.1 Dataset**

All experiments were based on the dataset provided in `data/rag.json`, which contains over 2,000 query–context pairs. Each record includes:

- a **query** (user question),
    
- its **gold answer**,
    
- a **question type** (_inference_, _comparison_, or _temporal_), and
    
- retrieved documents used as context.
    

These question types were used to test how well each model handled reasoning, factual comparison, and time-related understanding.
### **2.2 Stage 1: Retrieval Evaluation**

The first stage focused on ranking retrieved passages using several rankers.  
Each ranker produced a JSON file in the `/output/` directory containing ranked documents for every query.

The following configurations were used:

| Ranker                          | Description                                                              |
| ------------------------------- | ------------------------------------------------------------------------ |
| **A (BM25)**                    | Classic term-frequency model used as a lexical baseline.                 |
| **B (Falcon Embedding)**        | Dense embedding retriever using `sentence-transformers` representations. |
| **C (Dolphin / Mistral)**       | Semantic retrieval using transformer-based embeddings.                   |
| **D (Reranker)**                | Cross-encoder reranker to improve document ordering consistency.         |
| **E (Hybrid)**                  | Combines lexical and dense retrieval scores.                             |
| **F (RAG Candidate Retriever)** | Same as E but tuned for RAG input (shorter context chunks).              |
### **2.3 Stage 2: Retrieval-Augmented Generation (RAG)**

Stage 2 extended the pipeline by feeding top-ranked passages (from Ranker E and F) into large language models.  
The goal was to test how retrieval quality affects the accuracy and coherence of generated answers.

The RAG process was implemented in `rag_stage2.py`.  
Each query’s top-3 retrieved contexts were combined into a prompt formatted as:
```
Context: <retrieved text>

Query: <question>

Answer from context only, concisely:
```
The model then generated its answer using the Hugging Face Transformers interface.

The models tested were:

- `Falcon-7B-Instruct` (precision-focused),
    
- `Dolphin-2.6-Mistral-7B` (recall-focused),
    
- `Qwen2-7B-Instruct` (balanced performance).
    

The best results were produced by **Qwen2-7B-Instruct**, which generated coherent and context-relevant outputs while maintaining reasonable runtime and GPU efficiency.

### **2.4 Evaluation Metrics**

RAG outputs were evaluated using `eval_rag.py`, producing metrics per question type and overall:

- **Precision** – how much of the generated content is factually correct.
    
- **Recall** – how much of the gold answer information is captured.
    
- **F1 Score** – harmonic mean of precision and recall.
    
- **ROUGE-L** – measures longest common subsequence overlap (text similarity).
    

All models were compared under the same test set using these metrics to ensure consistency.

# Experiments

```
Evaluating: .\output\rankerA.json
Hits@10: 0.2599
Hits@4: 0.1911
MAP@10: 0.0531
MRR@10: 0.1433
NDCG@10: 0.0869
--------------------
Evaluating: .\output\rankerB.json
Hits@10: 0.3047
Hits@4: 0.2417
MAP@10: 0.0668
MRR@10: 0.1804
NDCG@10: 0.1066
--------------------
Evaluating: .\output\rankerC.json
Hits@10: 0.3069
Hits@4: 0.2408
MAP@10: 0.0639
MRR@10: 0.1696
NDCG@10: 0.1041
--------------------
Evaluating: .\output\rerankerD.json
Hits@10: 0.3135
Hits@4: 0.2373
MAP@10: 0.0674
MRR@10: 0.1815
NDCG@10: 0.1087
--------------------
Evaluating: .\output\rankerE.json
Hits@10: 0.9525
Hits@4: 0.8271
MAP@10: 0.3560
MRR@10: 0.6562
NDCG@10: 0.5661
--------------------
Evaluating: .\output\rankerF.json
Hits@10: 0.9468
Hits@4: 0.8035
MAP@10: 0.3591
MRR@10: 0.6626
NDCG@10: 0.5691
--------------------
```


|Ranker|Retrieval Type|Model Used|Hits@10|MRR@10|NDCG@10|Key Observation|
|:--|:--|:--|:-:|:-:|:-:|:--|
|**A**|Lexical|BM25|0.2599|0.1433|0.0869|Classic lexical match; weak on semantics|
|**B**|Dense|all-MiniLM-L6-v2|0.3047|0.1804|0.1066|Better contextual retrieval than BM25|
|**C**|Hybrid|BM25 + MiniLM|0.3069|0.1696|0.1041|Combines strengths of lexical + semantic|
|**D**|**Dense + Reranker**|MiniLM + BGE Cross-Encoder|**0.3135**|**0.1815**|**0.1087**|Reranking boosts precision slightly|
|**E**|Dense|**BGE-base-en-v1.5**|**0.9525**|**0.6562**|**0.5661**|Massive leap; top retrieval accuracy|
|**F**|Dense|**E5-base-v2**|**0.9468**|**0.6626**|**0.5691**|Similar to E; robust QA alignment|

### **Brief Analysis (bullet style)**

- **Performance Trend:** BM25 < Dense < Hybrid < Reranker ≪ Instruction-tuned Dense.
    
- **Reranker D:** Achieves minor precision gain vs. pure dense but is computationally heavier.
    
- **Rankers E & F:** Represent current SOTA retrievers — high semantic match, excellent ranking consistency.
    
- **Choice for Stage 2 (RAG):** Use **Ranker E and F** as upstream retrievers for the generative stage since they provide the cleanest, most relevant contexts.

### **Stage 1 – Retrieval Evaluation**

In Stage 1, six retrieval methods were compared to assess document ranking effectiveness. Traditional BM25 served as the lexical baseline, while dense and hybrid models introduced semantic understanding through contextual embeddings. Results show a consistent improvement from BM25 (Hits@10 = 0.26) to dense (≈ 0.30) and reranking approaches (≈ 0.31). The strongest gains came from instruction-tuned dense retrievers, **BGE-base-en-v1.5** and **E5-base-v2**, achieving near-perfect recall (Hits@10 > 0.94) and substantially higher MRR and NDCG scores. These findings confirm that semantically aligned dense retrievers offer superior context selection, motivating their integration with large language models in Stage 2’s RAG generation pipeline.







## **Stage 2 – Retrieval-Augmented Generation (RAG) Evaluation**

Stage 2 tested how much retrieval quality from Stage 1 influenced the language models’ ability to generate factual and concise answers. The experiment used **Ranker E** and **Ranker F** outputs as input contexts for three instruction-tuned LLMs: **Falcon-7B**, **Dolphin-2.6-Mistral**, and **Qwen2-7B**. Each query’s top-3 passages were combined into a structured prompt with a simple rule — answer _only_ from the provided context.

The evaluation script (`eval_rag.py`) measured factual accuracy and overlap with gold answers using **Precision**, **Recall**, **F1**, and **ROUGE-L**.

|Model + Ranker|Precision|Recall|F1|ROUGE-L|Key Observation|
|---|---|---|---|---|---|
|**Falcon-7B + E**|0.06|0.84|0.09|0.11|High recall but weak factual control.|
|**Dolphin-7B + F**|0.03|0.53|0.04|0.05|Inconsistent output; often generic.|
|**Qwen2-7B + E**|**0.24**|**0.82**|**0.33**|**0.35**|Strong contextual reasoning and accuracy.|
|**Qwen2-7B + F**|**0.23**|**0.82**|**0.31**|**0.35**|Similar strength; stable across retrievers.|




# Conclusions



# References

[^1]: 
