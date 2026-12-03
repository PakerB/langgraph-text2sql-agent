"""The shared decider (DeepSeek with thinking).

Used in two places with the same prompt:
  - generation (agent.py): stored copies, values contained in other values, half-handled NULL/blank values, join
    fan-out and all-NULL output columns, only after code has shown that the two readings give different results;
  - selection (selection.py): every point where the candidate groups differ.

Input: question + evidence, optionally the specification, and a list of points. Each point has options A, B, ...
(SQL, result, data facts). The model says which options do what the question asks and copies VERBATIM the sentence of
the question/evidence that settles the point, or answers "open".
Code checks the quote: it must occur verbatim in the question/evidence after ignoring case, quote marks and extra
spaces. Otherwise the point counts as not decided (status "bad_quote"). No counting, no scoring.
"""
import json
import re

from langchain_core.messages import HumanMessage

from .common import invoke_with_retry, message_text, official_question_block
from .reading_rules import DATA_RULES, RANKS, WORDS

PROMPT = """You are deciding how a text-to-SQL question on a SQLite database must be read. Code ran queries on the real data and found points where different readings give different results. For each point, decide from the question and the evidence which option does what the question asks.

Question (the line before it, if any, is evidence explaining meanings):
{question}

How to read the question (the same rules the SQL writers followed):
{ranks}
{data_rules}
{context}
Points:
{points}

For each point give:
- "right": the labels of the options that do what the question asks, or "open" if no sentence of the question or evidence settles this point;
- "sentence": the whole sentence of the question or evidence that settles it, copied exactly as written (empty when "open");
- "why": one short sentence.{guess_rule}

Answer with JSON only: {{"points": [{{"point": 1, "right": ["A"], "sentence": "...", "why": "..."}}]{guess_json}}}"""

GUESS_RULE = """
- "guess": for a point you mark "open", the label of the option you think the question most likely means, after reading the question again.
Finally give "overall_guess": the number of the candidate that you think answers the question best as a whole, after reading the question again."""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'`“”‘’]", "", (s or "").lower())).strip(" .,;:")


def quote_exact(quote: str, text: str) -> bool:
    """Accept only a verbatim match after normalisation (no fuzzy word-share matching)."""
    qn = _norm(quote)
    return bool(qn) and qn != "none" and qn in _norm(text)


def full_sentence(quote: str, text: str) -> str:
    """The full sentence of the question/evidence that contains the quote (recorded; a partial quote is kept with its full sentence)."""
    for s in re.split(r"(?<=[.?!;])\s+|\n", text):
        if _norm(quote) and _norm(quote) in _norm(s):
            return s.strip()
    return quote


def _parse(text: str):
    m = re.search(r"```json\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d.get("points"), list) else None


def render_points(points: list) -> str:
    out = []
    for n, p in enumerate(points, 1):
        lines = [f"Point {n} ({p['kind']}): {p['what']}"]
        if p.get("facts"):
            lines.append("Facts from the data: " + p["facts"])
        for o in p["options"]:
            lines.append(f"Option {o['label']}: {o['text']}")
            if o.get("sql"):
                lines.append(f"  SQL: {o['sql']}")
            if o.get("result"):
                lines.append("  Result:\n    " + o["result"].replace("\n", "\n    "))
            if o.get("note"):
                lines.append(f"  Note: {o['note']}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


def decide(llm, q: dict, points: list, context: str = "", want_guess: bool = False, tries: int = 3) -> dict:
    """points: [{"kind", "what", "facts", "options": [{"label": "A", "text", "sql", "result", "note"}]}].
    Returns {"points": [{"right": [labels] | "open", "sentence", "sentence_full", "status", "why", "guess"}],
             "overall_guess", "usage", "reasoning_chars", "reasoning" (thinking text), "raw"}.
    status: decided | open | bad_quote (quote not found verbatim) | bad_answer (reply could not be read)."""
    block = official_question_block(q)
    prompt = PROMPT.format(question=block, ranks=RANKS, data_rules=DATA_RULES + "\n" + WORDS,
                           context=("\n" + context.strip() + "\n") if context else "", points=render_points(points),
                           guess_rule=GUESS_RULE if want_guess else "",
                           guess_json=', "overall_guess": 1' if want_guess else "")
    usage, reasoning, parsed, raw = {"input_tokens": 0, "output_tokens": 0}, 0, None, ""
    thoughts = []  # thinking text of each call (the call is repeated when the reply cannot be read)
    for _ in range(tries):
        reply = invoke_with_retry(llm, [HumanMessage(prompt)])
        u = reply.usage_metadata or {}
        usage = {k: usage[k] + u.get(k, 0) for k in usage}
        rc = (reply.additional_kwargs or {}).get("reasoning_content") or ""
        reasoning += len(rc)
        thoughts.append(rc)
        raw = message_text(reply.content)
        parsed = _parse(raw)
        if parsed:
            break
    answers = {}
    for a in (parsed or {}).get("points") or []:
        try:
            answers[int(a.get("point"))] = a
        except (TypeError, ValueError):
            continue
    out = []
    for n, p in enumerate(points, 1):
        labels = [str(o["label"]) for o in p["options"]]
        a = answers.get(n)
        if a is None:
            out.append({"right": "open", "status": "bad_answer", "sentence": "", "why": "", "guess": None})
            continue
        right, sentence = a.get("right"), str(a.get("sentence") or "").strip()
        guess = str(a.get("guess")) if a.get("guess") is not None else None
        guess = guess if guess in labels else None
        rec = {"sentence": sentence, "why": str(a.get("why") or ""), "guess": guess}
        if isinstance(right, str) and right.lower() == "open":
            out.append({**rec, "right": "open", "status": "open"})
            continue
        right = [str(x) for x in (right if isinstance(right, list) else [right]) if str(x) in labels]
        if not right:
            out.append({**rec, "right": "open", "status": "bad_answer"})
        elif not quote_exact(sentence, block):
            out.append({**rec, "right": right, "status": "bad_quote"})
        else:
            out.append({**rec, "right": right, "status": "decided", "sentence_full": full_sentence(sentence, block)})
    og = (parsed or {}).get("overall_guess")
    return {"points": out, "overall_guess": str(og) if og is not None else None, "usage": usage,
            "reasoning_chars": reasoning, "reasoning": "\n\n----- (retry) -----\n\n".join(thoughts), "raw": raw,
            "prompt_chars": len(prompt)}
