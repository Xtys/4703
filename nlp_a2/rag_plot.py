import matplotlib.pyplot as plt
import numpy as np

types = ["Inference", "Comparison", "Temporal"]
# F1 data for all 8 pairs (E dashed, F solid)
qwen_e = [0.33, 0.02, 0.04]
qwen_f = [0.31, 0.02, 0.04]
dolphin_e = [0.45, 0.06, 0.06]
dolphin_f = [0.47, 0.07, 0.06]
mistral_e = [0.09, 0.01, 0.02]
mistral_f = [0.09, 0.01, 0.02]
falcon_e = [0.35, 0.20, 0.11]
falcon_f = [0.43, 0.25, 0.15]

plt.figure(figsize=(10, 6))
linestyles = {"E": "--", "F": "-"}
colors = {"Qwen": "blue", "Dolphin": "green", "Mistral": "red", "Falcon": "orange"}
for llm in ["Qwen", "Dolphin", "Mistral", "Falcon"]:
    e_data = locals()[f"{llm.lower()}_e"]
    f_data = locals()[f"{llm.lower()}_f"]
    plt.plot(
        types,
        e_data,
        marker="o",
        linestyle=linestyles["E"],
        color=colors[llm],
        label=f"{llm}-E",
    )
    plt.plot(
        types,
        f_data,
        marker="s",
        linestyle=linestyles["F"],
        color=colors[llm],
        label=f"{llm}-F",
    )

plt.xlabel("Question Type")
plt.ylabel("F1 Score")
plt.title("RAG F1 Trends Across Question Types for All 8 Pairs")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("rag_f1_curve.png", dpi=300)
plt.show()
