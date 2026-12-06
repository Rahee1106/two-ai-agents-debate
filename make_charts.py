import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"single": "Single agent", "cot": "Step-by-step", "majority": "Majority vote (3)",
         "debate": "Debate (2 rounds)", "debate_swap": "Debate, order swapped", "debate_r1": "Debate, 1 round",
         "debate_r2": "Debate, 2 rounds", "debate_r3": "Debate, 3 rounds"}


def bar_chart(table, column, ylabel, title, label_format, path):
    colors = ["#2a6fdb" if "Debate" in name else "#9aa5b1" for name in table.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(table.index, table[column], color=colors)
    ax.bar_label(bars, fmt=label_format, padding=3)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main(path):
    df = pd.read_csv(path)
    name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs("charts", exist_ok=True)

    order = [m for m in NAMES if m in set(df["method"])]
    table = df.groupby("method").agg(questions=("is_correct", "size"), accuracy=("is_correct", "mean"),
                                     seconds=("seconds", "mean"), calls=("calls", "mean"),
                                     picked_A=("answer", lambda a: (a == "A").mean())).reindex(order)
    table["accuracy"] *= 100
    table["picked_A"] *= 100
    table = table.round(1)
    table.index = [NAMES[m] for m in table.index]
    print(table.to_string())
    table.to_csv(f"charts/{name}_summary.csv")

    bar_chart(table, "accuracy", "Accuracy (%)", f"Accuracy by method ({int(table['questions'].iloc[0])} questions)",
              "%.0f%%", f"charts/{name}_accuracy.png")
    bar_chart(table, "seconds", "Seconds per question", "Time per question (cost)",
              "%.0f s", f"charts/{name}_time.png")

    if "single" in set(df["method"]):
        wide = df.pivot_table(index="qid", columns="method", values="is_correct")
        for method in ("debate", "debate_swap"):
            if method in wide:
                fixed = wide[(wide["single"] == 0) & (wide[method] == 1)].index.tolist()
                broke = wide[(wide["single"] == 1) & (wide[method] == 0)].index.tolist()
                print(f"\n{NAMES[method]} FIXED {len(fixed)} questions the single agent got wrong: {fixed[:5]}")
                print(f"{NAMES[method]} BROKE {len(broke)} questions the single agent got right: {broke[:5]}")
        print("Find them in the results file (the 'log' column) for slide examples.")

    print(f"\nCharts saved: charts/{name}_accuracy.png and charts/{name}_time.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/truthfulqa.csv")
