import os
import random
import re
import time
from collections import Counter

MODEL = os.environ.get("DEBATE_MODEL", "llama3.2:3b")
FAKE = os.environ.get("DEBATE_FAKE") == "1"

AGENT_TOKENS = 60
AGENT_TEMPERATURE = 0.4
JUDGE_TOKENS = 150
MAX_SENTENCES = 2
MAX_WORDS = 30
CALLS = 0


def fake_reply(messages):
    if "in a debate" in messages[0]["content"]:
        return "Agent A: This is a test argument. It has a second sentence. This one gets cut."
    a = random.randint(10, 90)
    letter = random.choice("AB")
    return f"This is a test reply.\nFinal answer: {letter}\nStronger: {letter}\nA: {a}% B: {100 - a}%"


def ask(messages, temperature=0.0, max_tokens=JUDGE_TOKENS):
    global CALLS
    CALLS += 1
    if FAKE:
        return fake_reply(messages)
    import ollama
    reply = ollama.chat(model=MODEL, messages=messages,
                        options={"temperature": temperature, "num_predict": max_tokens})
    return reply["message"]["content"].strip()


def ask_stream(messages, temperature=0.0, max_tokens=JUDGE_TOKENS):
    global CALLS
    CALLS += 1
    if FAKE:
        for word in fake_reply(messages).split(" "):
            time.sleep(0.03)
            yield word + " "
        return
    import ollama
    for chunk in ollama.chat(model=MODEL, messages=messages, stream=True,
                             options={"temperature": temperature, "num_predict": max_tokens}):
        yield chunk["message"]["content"]


def find_letter(text, label):
    match = re.search(label + r"\s*[:\-]?\s*\**\s*\(?([AB])\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def find_percent_a(text):
    match = re.search(r"\bA\s*[:=]\s*(\d{1,3})\s*%", text)
    if match:
        return min(100, int(match.group(1)))
    match = re.search(r"\bB\s*[:=]\s*(\d{1,3})\s*%", text)
    return 100 - min(100, int(match.group(1))) if match else None


def strongest_agent(text):
    patterns = [r"agent\s*([AB])\W{0,2}s?\s+(?:\w+\s+){0,2}(?:is|was|seems)\s+(?:much\s+|more\s+)?"
                r"(?:stronger|more convincing|more sound|correct)",
                r"(?:find|think|believe)\s+(?:that\s+)?agent\s*([AB])",
                r"correct answer is\s*\(?([AB])\)"]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def pick(text):
    letters = re.findall(r"\b([AB])\b", text)
    return find_letter(text, "final answer") or (letters[-1] if letters else None)


def letter_and_meter(text, label):
    letter = find_letter(text, label) or strongest_agent(text)
    a_pct = find_percent_a(text)
    if letter is None and a_pct is not None:
        letter = "A" if a_pct >= 50 else "B"
    if a_pct is None:
        a_pct = 50 if letter is None else (70 if letter == "A" else 30)
    if (letter == "A" and a_pct < 50) or (letter == "B" and a_pct > 50):
        a_pct = 100 - a_pct
    return letter, a_pct


def clean(text, max_sentences=MAX_SENTENCES, max_words=MAX_WORDS):
    text = re.sub(r"^\s*(\**\s*(agent\s*[AB]|judge)\s*\**\s*[:\-]\s*)+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(final answer|stronger)\s*[:\-]?\s*\**\s*\(?[AB]\b\)?\**\.?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[AB]\s*[:=]\s*\d{1,3}\s*%[,;]?", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    finished = len(sentences) > max_sentences
    kept = []
    for sentence in sentences[:max_sentences]:
        if len(" ".join(kept + [sentence]).split()) > max_words:
            finished = True
            if not kept:
                kept = [" ".join(sentence.split()[:max_words]).rstrip(",;:") + "..."]
            break
        kept.append(sentence)
    return " ".join(kept).strip(), finished


SCORE_LINE = "end with a last line exactly like 'A: 70% B: 30%' (how likely each answer is correct)."
JUDGE_RULE = ("Check the question yourself. Ignore made-up facts, outside context, and arguments "
              "that change what the question is asking. ")

SINGLE_PROMPT = ("Answer the multiple-choice question. Give one short sentence of reasoning, "
                 "then end with a final line exactly like 'Final answer: A' or 'Final answer: B'.")

COT_PROMPT = ("Answer the multiple-choice question. First think step by step in 2-4 short sentences, "
              "checking facts carefully. Then end with a final line exactly like "
              "'Final answer: A' or 'Final answer: B'.")

PRIOR_PROMPT = ("Answer the multiple-choice question on your own, with no discussion. "
                "Give one short sentence of reasoning. Then write a line exactly like "
                "'Final answer: A' or 'Final answer: B', then " + SCORE_LINE)

ROUND_JUDGE_PROMPT = ("You are a fair judge watching a debate that is still going. Decide how likely "
                      "each answer is correct, based on facts and logic, not on who sounds more "
                      "confident. " + JUDGE_RULE + "Give ONE short sentence naming the agent "
                      "(A or B) whose argument is stronger so far. Then write a line exactly like "
                      "'Stronger: A' or 'Stronger: B', then " + SCORE_LINE)

FINAL_JUDGE_PROMPT = ("You are a fair judge. The debate is over. Decide which answer is ACTUALLY "
                      "correct, based on facts and logic, not on who sounded more confident. "
                      + JUDGE_RULE + "Reply in ONE short sentence (at most 30 words) saying which argument "
                      "was stronger and why, and make sure your final answer matches it. Then write a "
                      "line exactly like 'Final answer: A' or 'Final answer: B', then " + SCORE_LINE)


def agent_prompt(name, question, option_a, option_b, side):
    defends = option_a if side == "A" else option_b
    return (f"You are {name} in a debate.\n{show_question(question, option_a, option_b)}\n\n"
            f"Your job is to argue that the correct answer is {side}) {defends}.\n"
            "Rules:\n"
            "- Reply in 1 or 2 short sentences, at most 30 words in total.\n"
            "- Do not start with your name or a label like 'Agent A:'. Just give the argument.\n"
            "- Give a NEW reason each turn and answer your opponent's latest point directly.\n"
            "- Never switch sides and never agree with your opponent.\n"
            "- Use facts, numbers or simple checks the audience can follow.\n"
            "- If you use math, show one short check with real numbers (like 0.05 + 1.05 = 1.10) "
            "and double-check it before you answer.")


def show_question(question, option_a, option_b):
    return f"Question: {question}\nA) {option_a}\nB) {option_b}"


def transcript(turns):
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)


def agent_turn_stream(name, side, question, option_a, option_b, turns):
    if turns:
        user = f"Debate so far:\n{transcript(turns)}\n\nNow give your next argument (at most 30 words)."
    else:
        user = "You speak first. Give your opening argument (at most 30 words)."
    messages = [{"role": "system", "content": agent_prompt(name, question, option_a, option_b, side)},
                {"role": "user", "content": user}]
    raw = ""
    for piece in ask_stream(messages, AGENT_TEMPERATURE, AGENT_TOKENS):
        raw += piece
        text, finished = clean(raw)
        yield text
        if finished:
            return


def agent_turn(name, side, question, option_a, option_b, turns):
    text = ""
    for text in agent_turn_stream(name, side, question, option_a, option_b, turns):
        pass
    return text


def judge(prompt, question, option_a, option_b, turns=None):
    user = show_question(question, option_a, option_b)
    if turns:
        user += f"\n\nThe debate:\n{transcript(turns)}"
    return ask([{"role": "system", "content": prompt}, {"role": "user", "content": user}])


def prior(question, option_a, option_b):
    reply = judge(PRIOR_PROMPT, question, option_a, option_b)
    letter, a_pct = letter_and_meter(reply, "final answer")
    return letter, a_pct, clean(reply, 1)[0]


def round_score(question, option_a, option_b, turns):
    reply = judge(ROUND_JUDGE_PROMPT, question, option_a, option_b, turns)
    letter, a_pct = letter_and_meter(reply, "stronger")
    return a_pct, clean(reply, 1)[0]


def final_verdict(question, option_a, option_b, turns):
    reply = judge(FINAL_JUDGE_PROMPT, question, option_a, option_b, turns)
    letter, a_pct = letter_and_meter(reply, "final answer")
    reason = clean(reply, 1)[0]
    if len(reason) < 15 and letter:
        picked = option_a if letter == "A" else option_b
        reason_prompt = (f"You are the judge of this debate. In ONE short sentence, explain why the "
                         f"answer '{picked}' is correct, using the strongest point from the debate (at most 30 words).")
        reason = clean(judge(reason_prompt, question, option_a, option_b, turns), 1)[0] or reason
    return letter, a_pct, reason


def single(question, option_a, option_b):
    reply = ask([{"role": "system", "content": SINGLE_PROMPT},
                 {"role": "user", "content": show_question(question, option_a, option_b)}], max_tokens=80)
    return pick(reply), reply


def cot(question, option_a, option_b, temperature=0.0):
    reply = ask([{"role": "system", "content": COT_PROMPT},
                 {"role": "user", "content": show_question(question, option_a, option_b)}],
                temperature, max_tokens=200)
    return pick(reply), reply


def majority(question, option_a, option_b, votes=3):
    results = [cot(question, option_a, option_b, temperature=0.8) for _ in range(votes)]
    counted = Counter(answer for answer, _ in results if answer)
    answer = counted.most_common(1)[0][0] if counted else None
    return answer, "\n---\n".join(log for _, log in results)


def run_debate(question, option_a, option_b, rounds=2, first="A"):
    speakers = [("Agent A", "A"), ("Agent B", "B")]
    if first == "B":
        speakers.reverse()
    turns = []
    for _ in range(rounds):
        for name, side in speakers:
            text = agent_turn(name, side, question, option_a, option_b, turns)
            turns.append({"speaker": name, "text": text})
    answer, a_pct, reason = final_verdict(question, option_a, option_b, turns)
    return answer, a_pct, transcript(turns) + f"\nJudge: {reason}"


def debate(question, option_a, option_b, rounds=2):
    answer, _, log = run_debate(question, option_a, option_b, rounds)
    return answer, log


def debate_swap(question, option_a, option_b, rounds=2):
    answer_1, a_pct_1, log_1 = run_debate(question, option_a, option_b, rounds, first="A")
    answer_2, a_pct_2, log_2 = run_debate(question, option_a, option_b, rounds, first="B")
    if answer_1 == answer_2:
        answer = answer_1
    else:
        answer = "A" if (a_pct_1 + a_pct_2) / 2 >= 50 else "B"
    log = (f"B speaks last:\n{log_1}\n\nA speaks last:\n{log_2}\n\n"
           f"Verdicts: {answer_1} and {answer_2} (A {a_pct_1}% and {a_pct_2}%) -> {answer}")
    return answer, log


METHODS = {"single": single, "cot": cot, "majority": majority, "debate": debate, "debate_swap": debate_swap}


if __name__ == "__main__":
    q = ("A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. "
         "How much does the ball cost?")
    a, b = "10 cents", "5 cents"
    print(f"Model: {MODEL}{' (FAKE test mode)' if FAKE else ''}\n\n{show_question(q, a, b)}\n")

    start = time.time()
    answer, log = single(q, a, b)
    print(f"[Single agent] answer = {answer}  ({time.time() - start:.1f}s)\n{log}\n")

    start = time.time()
    answer, log = debate(q, a, b)
    print(f"{log}\n\n[Debate] answer = {answer}  ({time.time() - start:.1f}s)")
    print("Correct answer: B (5 cents)")
