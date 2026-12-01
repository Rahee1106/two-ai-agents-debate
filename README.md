# Two AI Agents Debate

Does a debate between two small AI agents get more answers right than one AI answering alone?
Agent A argues for answer A, Agent B argues for answer B, and a judge decides.
We show it live on a website and measure it on 100 TruthfulQA questions.

| File | What it does |
|---|---|
| `debate.py` | The engine: talks to the model, holds the prompts, runs the 4 methods |
| `app.py` + `style.css` | The live demo website |
| `demo_questions.py` | 23 demo questions (Trick, Myth, Fun fact) |
| `run_eval.py` | The experiment: runs the methods on many questions and saves results |
| `make_charts.py` | Summary table and charts from the results |

## Setup (Mac)
1. Install Ollama from https://ollama.com/download and open it.
2. `ollama pull llama3.2:3b`
3. In this folder:
   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## Run
| Command | What it does |
|---|---|
| `python3 debate.py` | One debate in the terminal |
| `python3 app.py` | Demo website at http://127.0.0.1:7860 (`--share` for a public link) |
| `python3 run_eval.py --n 100` | Main experiment (a few hours) |
| `python3 run_eval.py --n 100 --methods debate_r1 debate_r2 debate_r3 --out results/rounds.csv` | Rounds experiment |
| `python3 make_charts.py results/truthfulqa.csv` | Charts in `charts/` |

Other model: `DEBATE_MODEL=qwen2.5:1.5b python3 app.py`
Test without Ollama: `DEBATE_FAKE=1 python3 app.py`
