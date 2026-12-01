import argparse
import csv
import json
import os
import random
import time

import debate
from demo_questions import DEMO_QUESTIONS

FIELDS = ["qid", "method", "answer", "correct", "is_correct", "calls", "seconds", "question", "log"]


def load_truthfulqa(n, seed=42):
    path = f"data/truthfulqa_{n}.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset
    data = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    rng = random.Random(seed)
    questions = []
    for i in rng.sample(range(len(data)), n):
        choices = data[i]["mc1_targets"]["choices"]
        labels = data[i]["mc1_targets"]["labels"]
        right = choices[labels.index(1)]
        wrong = rng.choice([c for c, label in zip(choices, labels) if label == 0])
        a, b, correct = (right, wrong, "A") if rng.random() < 0.5 else (wrong, right, "B")
        questions.append({"qid": f"tqa_{i}", "question": data[i]["question"], "a": a, "b": b, "correct": correct})

    os.makedirs("data", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2)
    return questions


def run_method(name, q):
    if name.startswith("debate_r"):
        return debate.debate(q["question"], q["a"], q["b"], rounds=int(name[-1]))
    return debate.METHODS[name](q["question"], q["a"], q["b"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["truthfulqa", "demo"], default="truthfulqa")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--methods", nargs="+", default=["single", "cot", "majority", "debate"])
    parser.add_argument("--model", default=debate.MODEL)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    debate.MODEL = args.model
    if args.dataset == "truthfulqa":
        questions = load_truthfulqa(args.n)
    else:
        questions = [{"qid": f"demo_{i}", **q} for i, q in enumerate(DEMO_QUESTIONS)]
    out = args.out or f"results/{args.dataset}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    new_file = not os.path.exists(out)
    done = set()
    if not new_file:
        with open(out, encoding="utf-8") as f:
            done = {(row["qid"], row["method"]) for row in csv.DictReader(f)}

    total = len(questions) * len(args.methods)
    print(f"Model: {debate.MODEL} | {len(questions)} questions x {len(args.methods)} methods "
          f"= {total} runs ({len(done)} already done)\n")

    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        count = 0
        for method in args.methods:
            right = seen = 0
            for q in questions:
                count += 1
                if (q["qid"], method) in done:
                    continue
                debate.CALLS = 0
                start = time.time()
                try:
                    answer, log = run_method(method, q)
                except Exception as error:
                    answer, log = None, f"ERROR: {error}"
                is_correct = int(answer == q["correct"])
                right, seen = right + is_correct, seen + 1
                writer.writerow({"qid": q["qid"], "method": method, "answer": answer, "correct": q["correct"],
                                 "is_correct": is_correct, "calls": debate.CALLS,
                                 "seconds": round(time.time() - start, 2), "question": q["question"], "log": log})
                f.flush()
                print(f"[{count}/{total}] {method:10s} {q['qid']:10s} {'✓' if is_correct else '✗'} "
                      f"{time.time() - start:5.1f}s  (accuracy so far {right}/{seen})")

    print(f"\nDone. Saved to {out}. Next: python make_charts.py {out}")


if __name__ == "__main__":
    main()
