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
--follow-given (PROMPT_GIVEN): the decider also sees the schema and the specification; it follows the item that decides
a point (status "item"), may quote a schema description as well as a sentence, and answers "guess" instead of "open".
"""
import json
import re

from langchain_core.messages import HumanMessage

from .common import column_descriptions, invoke_with_retry, message_text, official_question_block
from .reading_rules import DATA_RULES, DATA_RULES_GIVEN, RANKS, RANKS_GIVEN, WORDS, WORDS_GIVEN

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

# --follow-given (2026-12-09, user decisions; q["_follow_given"], set by run.py from the specification record):
# - schema descriptions stand with the question and the evidence: the decider sees the schema the SQL writers saw and
#   may quote a column description or value meaning;
# - the decider sees the specification and follows its items, guess items included (it does not decide them again),
#   unless a whole sentence of the question or evidence, or a schema description, says otherwise (the rule the SQL
#   writers got);
# - no "open": when nothing given decides a point, the answer is "guess" and the code keeps its default (the SQL as
#   written, or for a stored copy the recompute rule).
_GIVEN_REPLACE = [
    ("decide from the question and the evidence which option does what the question asks.",
     "decide from the question, the evidence and the schema descriptions which option does what the question asks."),
    ("Question (the line before it, if any, is evidence explaining meanings):",
     "Schema (its column descriptions and value meanings are given by the task, like the question and the evidence):\n"
     "{schema}\n\nQuestion (the line before it, if any, is evidence explaining meanings):"),
    ('- "right": the labels of the options that do what the question asks, or "open" if no sentence of the question or '
     'evidence settles this point;\n'
     '- "sentence": the whole sentence of the question or evidence that settles it, copied exactly as written (empty '
     'when "open");',
     '- "right": the labels of the options that do what the question asks, or "guess" if nothing given decides this '
     'point (no item of the specification, no sentence, no schema description);\n'
     '- "item": the number of the specification item that decides this point, if one does (settled or guess): follow '
     'that item, do not decide it again;\n'
     '- "sentence": when no item decides the point, or when a whole sentence of the question or the evidence, or a '
     'schema description, says otherwise than the item: that sentence or description, copied exactly as written '
     '(else empty);'),
    ('{{"point": 1, "right": ["A"], "sentence": "...", "why": "..."}}',
     '{{"point": 1, "right": ["A"], "item": 3, "sentence": "...", "why": "..."}}'),
]
PROMPT_GIVEN = PROMPT
for _old, _new in _GIVEN_REPLACE:
    assert PROMPT_GIVEN.count(_old) == 1, _old
    PROMPT_GIVEN = PROMPT_GIVEN.replace(_old, _new)
_BLOCK_END = "Follow every item, settled and guess;"   # last line of spec.generation_block(given=True): for SQL writers


def spec_items(block: str) -> dict:
    """{item number: "(kind, status) decision"} from a spec.generation_block text (first line of each item)."""
    return {int(m.group(1)): m.group(2) for m in re.finditer(r"(?m)^(\d+)\. (\(.*)$", block or "")}


def _given_context(q: dict) -> str:
    block = q.get("_spec_block") or ""
    return "\n".join(x for x in block.split("\n") if not x.startswith(_BLOCK_END)).strip()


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


def _given_answer(a: dict, right, sentence: str, labels: list, block: str, descriptions: list, items: dict) -> dict:
    """--follow-given reading of one answer. status:
    guess (nothing given decides it; "open" is read the same way) | decided (a sentence of the question/evidence or a
    schema description, found verbatim) | item (the specification item it names exists) | bad_quote (a quote not found
    verbatim, or neither a quote nor an existing item) | bad_answer (labels unreadable)."""
    if isinstance(right, str) and right.lower() in ("guess", "open"):
        return {"right": "guess", "status": "guess"}
    right = [str(x) for x in (right if isinstance(right, list) else [right]) if str(x) in labels]
    if not right:
        return {"right": "guess", "status": "bad_answer"}
    if sentence:
        if quote_exact(sentence, block):
            return {"right": right, "status": "decided", "sentence_full": full_sentence(sentence, block)}
        if any(quote_exact(sentence, d) for d in descriptions):
            return {"right": right, "status": "decided", "sentence_full": sentence, "from_schema": True}
        return {"right": right, "status": "bad_quote"}
    try:
        n = int(a.get("item"))
    except (TypeError, ValueError):
        n = None
    if n in items:
        return {"right": right, "status": "item", "item": n, "item_text": items[n]}
    return {"right": right, "status": "bad_quote"}


def decide(llm, q: dict, points: list, context: str = "", want_guess: bool = False, tries: int = 3) -> dict:
    """points: [{"kind", "what", "facts", "options": [{"label": "A", "text", "sql", "result", "note"}]}].
    Returns {"points": [{"right": [labels] | "open", "sentence", "sentence_full", "status", "why", "guess"}],
             "overall_guess", "usage", "reasoning_chars", "reasoning" (thinking text), "raw"}.
    status: decided | open | bad_quote (quote not found verbatim) | bad_answer (reply could not be read).
    --follow-given (q["_follow_given"]): status decided | item | guess | bad_quote | bad_answer (see _given_answer);
    the specification comes from q["_spec_block"], so context must be empty."""
    block = official_question_block(q)
    given = bool(q.get("_follow_given"))
    if given:
        # --follow-given: the rules, the schema and the specification the SQL writers were given (see PROMPT_GIVEN).
        from .agent import annotate_semantic   # agent imports this module
        from .common import RICH_SCHEMA_DIR
        assert not want_guess and not context, "--follow-given is written for the generation checks (agent.py)"
        schema = annotate_semantic((RICH_SCHEMA_DIR / f"{q['db_id']}.txt").read_text(encoding="utf-8"), q["db_id"])
        context = _given_context(q)
        items = spec_items(context)
        descriptions = list(column_descriptions(schema).values())
        prompt = PROMPT_GIVEN.format(question=block, schema=schema, ranks=RANKS_GIVEN,
                                     data_rules=DATA_RULES_GIVEN + "\n" + WORDS_GIVEN,
                                     context=("\n" + context + "\n") if context else "", points=render_points(points),
                                     guess_rule="", guess_json="")
    else:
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
            out.append({"right": "guess" if given else "open", "status": "bad_answer", "sentence": "", "why": "",
                        "guess": None})
            continue
        right, sentence = a.get("right"), str(a.get("sentence") or "").strip()
        guess = str(a.get("guess")) if a.get("guess") is not None else None
        guess = guess if guess in labels else None
        rec = {"sentence": sentence, "why": str(a.get("why") or ""), "guess": guess}
        if given:
            out.append({**rec, **_given_answer(a, right, sentence, labels, block, descriptions, items)})
            continue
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
