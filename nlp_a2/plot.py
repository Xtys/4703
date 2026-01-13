import matplotlib.pyplot as plt
import numpy as np

# Data from your evals
rankers = ["A", "B", "C", "D", "E", "F"]
mrr = [0.1433, 0.1804, 0.1696, 0.1815, 0.6562, 0.6626]  # MRR@10
hits10 = [0.2599, 0.3047, 0.3069, 0.3135, 0.9525, 0.9468]  # Hits@10

x = np.arange(len(rankers))  # Label locations
width = 0.35  # Bar width

fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width / 2, mrr, width, label="MRR@10", color="skyblue", alpha=0.8)
bars2 = ax.bar(x + width / 2, hits10, width, label="Hits@10", color="orange", alpha=0.8)

# Labels and title
ax.set_xlabel("Ranker")
ax.set_ylabel("Score")
ax.set_title("Retrieval Metrics: MRR@10 vs. Hits@10 Across Rankers")
ax.set_xticks(x)
ax.set_xticklabels(rankers)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.7)

# Add value labels on bars
for bar in bars1 + bars2:
    height = bar.get_height()
    ax.annotate(
        f"{height:.3f}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )

plt.tight_layout()
plt.savefig("bar_chart.png", dpi=300, bbox_inches="tight")  # High-res for PDF
plt.show()
