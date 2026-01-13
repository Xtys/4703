import matplotlib.pyplot as plt

rankers = ["Ranker E", "Ranker F"]
precision = [0.10, 0.09]
recall = [0.59, 0.61]
f1 = [0.14, 0.13]
rouge = [0.15, 0.14]

x = range(len(rankers))
plt.figure(figsize=(8, 5))
plt.bar(x, precision, width=0.2, label="Precision")
plt.bar([p + 0.2 for p in x], recall, width=0.2, label="Recall")
plt.bar([p + 0.4 for p in x], f1, width=0.2, label="F1")
plt.bar([p + 0.6 for p in x], rouge, width=0.2, label="ROUGE-L")
plt.xticks([p + 0.3 for p in x], rankers)
plt.ylabel("Score")
plt.title("Qwen2-7B-Instruct — Ranker E vs F (RAG Stage 2)")
plt.legend()
plt.tight_layout()
plt.show()
