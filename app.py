import html
import sys
import time
from pathlib import Path

import gradio as gr

import debate
from demo_questions import DEMO_QUESTIONS

LABELS = [f"{i + 1}. [{q['cat']}] {q['question']}" for i, q in enumerate(DEMO_QUESTIONS)]
CSS = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
HEAD = """
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<script>
  if (!location.search.includes('__theme')) {
    const url = new URL(location); url.searchParams.set('__theme', 'light'); location.replace(url);
  }
</script>
"""


def new_state(question, option_a, option_b, correct):
    return {"q": question, "a": option_a, "b": option_b, "correct": correct,
            "status": "Ready", "live": False, "meter": 50, "from": 50, "animate": False,
            "note": "The meter starts when the debate starts", "msgs": [], "typing": None,
            "without": None, "with": None, "why": "", "seconds": None}


def esc(text):
    return html.escape(text or "")


def answer_text(s, letter):
    return s["a"] if letter == "A" else s["b"]


def tick(s, letter):
    if not s["correct"] or not letter:
        return ""
    return ' <span class="db-ok">✓</span>' if letter == s["correct"] else ' <span class="db-no">✗</span>'


def leaning(a_pct):
    if a_pct == 50:
        return "undecided (50/50)"
    side = "A" if a_pct > 50 else "B"
    return f"leaning <b>{side}</b> ({max(a_pct, 100 - a_pct)}%)"


def render(s):
    a_pct = int(s["meter"])

    msgs = []
    for m in s["msgs"]:
        if m["who"] == "judge":
            msgs.append(f'<div class="db-sys">{m["html"]}</div>')
        else:
            side, now = m["who"], " now" if m["now"] else ""
            msgs.append(f'<div class="db-row {side}{now}"><div class="db-av {side}">{side.upper()}</div>'
                        f'<div class="db-bub"><em>Agent {side.upper()} · round {m["round"]}</em>'
                        f'{esc(m["text"])}</div></div>')
    if s["typing"]:
        msgs.append(f'<div class="db-typing"><span><i></i><i></i><i></i></span>{esc(s["typing"])}</div>')
    if not msgs:
        msgs.append('<div class="db-empty">Press <b>Start debate</b> to begin</div>')

    result = ""
    if s["with"]:
        correct = f' Correct answer: <b>{esc(answer_text(s, s["correct"]))}</b>.' if s["correct"] else ""
        result = f"""
  <div class="db-result">
    <div class="item"><span class="lbl">Without debate</span><b>{esc(answer_text(s, s["without"]))}</b>{tick(s, s["without"])}</div>
    <div class="item"><span class="lbl">With debate</span><b>{esc(answer_text(s, s["with"]))}</b>{tick(s, s["with"])}</div>
    <div class="why">Judge: {esc(s["why"])}{correct} · {s["seconds"]} s</div>
  </div>"""

    live = ('<span class="db-live"><i></i>Debating live</span>' if s["live"]
            else '<span class="db-live idle"><i></i>Waiting</span>')
    scroll = "db-scroll full" if s["with"] else "db-scroll"
    bar = "db-fill anim" if s["animate"] else "db-fill"

    return f"""
<div class="db">
  <div class="db-head">
    <h1 class="db-title">Two AI Agents Debate</h1>
    <span class="db-status">{esc(s["status"])}</span>
  </div>
  <p class="db-q">{esc(s["q"])}</p>
  <div class="db-sides">
    <div class="db-side a"><small>Agent A defends</small><strong>{esc(s["a"])}</strong></div>
    <div class="db-side b"><small>Agent B defends</small><strong>{esc(s["b"])}</strong></div>
  </div>
  <div>
    <div class="db-meter-top">
      <span class="pa">A {a_pct}%</span><span class="note">{s["note"]}</span><span class="pb">B {100 - a_pct}%</span>
    </div>
    <div class="db-bar">
      <div class="{bar}" style="width:{a_pct}%; --from:{s['from']}%; --to:{a_pct}%"><span class="db-knot"></span></div>
      <span class="db-mid"></span>
    </div>
  </div>
  <div class="db-chat">
    <div class="db-chat-head">
      <span><span class="db-dots2"><i style="background:#1D4ED8"></i><i style="background:#C2410C;margin-left:-10px"></i></span><b>Agent A and Agent B</b></span>
      {live}
    </div>
    <div class="{scroll}"><div class="db-msgs">{''.join(msgs)}</div></div>
  </div>{result}
</div>"""


def preview(label):
    q = DEMO_QUESTIONS[LABELS.index(label)]
    return q["question"], q["a"], q["b"], q["correct"], render(new_state(q["question"], q["a"], q["b"], q["correct"]))


def run(question, option_a, option_b, correct, rounds):
    s = new_state(question.strip(), option_a.strip(), option_b.strip(), correct)
    question, option_a, option_b = s["q"], s["a"], s["b"]
    if not (question and option_a and option_b):
        s["status"] = "Please fill in the question and both answers"
        yield render(s)
        return

    rounds, start, turns = int(rounds), time.time(), []
    s["live"] = True

    def show():
        page = render(s)
        s["animate"] = False
        return page

    def move_meter(a_pct, note, judge_line):
        s["from"], s["meter"], s["animate"], s["typing"] = s["meter"], a_pct, True, None
        s["note"] = f"{note}: {leaning(a_pct)}"
        s["msgs"].append({"who": "judge", "html": judge_line})

    s["status"], s["typing"] = "Asking the AI before the debate", "The AI is answering alone first (no debate)"
    yield show()
    s["without"], a_pct, reason = debate.prior(question, option_a, option_b)
    move_meter(a_pct, "Before the debate",
               f"<b>Before the debate</b>, the AI alone is {leaning(a_pct)}. {esc(reason)}")
    yield show()

    for r in range(1, rounds + 1):
        for name, side in (("Agent A", "A"), ("Agent B", "B")):
            s["status"], s["typing"] = f"Round {r} of {rounds} · {name} speaking", f"{name} is typing"
            yield show()
            for m in s["msgs"]:
                m["now"] = False
            msg = {"who": side.lower(), "round": r, "text": "", "now": True}
            s["msgs"].append(msg)
            s["typing"] = None
            for text in debate.agent_turn_stream(name, side, question, option_a, option_b, turns):
                msg["text"] = text
                yield show()
            turns.append({"speaker": name, "text": msg["text"]})

        if r < rounds:
            s["status"], s["typing"] = f"Round {r} of {rounds} · judge is scoring", "Judge is reading the chat"
            yield show()
            a_pct, reason = debate.round_score(question, option_a, option_b, turns)
            move_meter(a_pct, f"After round {r}",
                       f"<b>Judge after round {r}:</b> {leaning(a_pct)}. {esc(reason)}")
            yield show()

    s["status"], s["typing"] = "Judge is deciding", "Judge is reading the whole debate"
    yield show()
    s["with"], a_pct, reason = debate.final_verdict(question, option_a, option_b, turns)
    s["why"] = reason or f"The judge picked {s['with']}) {answer_text(s, s['with'])}."
    for m in s["msgs"]:
        m["now"] = False
    move_meter(a_pct, "Final verdict", f"<b>Final verdict:</b> {esc(s['why'])}")
    s["live"], s["seconds"], s["status"] = False, int(time.time() - start), f"Done · {debate.MODEL}"
    yield show()


with gr.Blocks(title="Two AI Agents Debate") as demo:
    with gr.Row(equal_height=True):
        picker = gr.Dropdown(LABELS, value=LABELS[0], label="Question", scale=5)
        rounds = gr.Slider(1, 3, value=2, step=1, label="Rounds", scale=1)
        start_btn = gr.Button("Start debate", variant="primary", scale=1, size="lg", elem_id="db-start")
    with gr.Accordion("Ask your own question", open=False):
        question = gr.Textbox(label="Question", value=DEMO_QUESTIONS[0]["question"])
        with gr.Row():
            option_a = gr.Textbox(label="Answer A (Agent A defends this)", value=DEMO_QUESTIONS[0]["a"])
            option_b = gr.Textbox(label="Answer B (Agent B defends this)", value=DEMO_QUESTIONS[0]["b"])
    correct = gr.State(DEMO_QUESTIONS[0]["correct"])
    stage = gr.HTML(preview(LABELS[0])[-1])

    picker.change(preview, picker, [question, option_a, option_b, correct, stage])
    for box in (question, option_a, option_b):
        box.input(lambda: "", None, correct)
    start_btn.click(run, [question, option_a, option_b, correct, rounds], stage, show_progress="hidden")


if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, css=CSS, head=HEAD)
