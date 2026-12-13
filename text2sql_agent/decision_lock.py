"""--decision-lock (2026-12-09, design cv/thiet_ke_decision_lock_v1.md, user decisions in its section 8).

The specification is written by several calls instead of one long thinking call:
  0  lookups with run_sql (thinking, at most MAX_TOOL_ROUNDS replies), as in --write-mode plain;
  G1 output + counting unit      (thinking)
  G2 columns + joins             (thinking)
  G3 filters, scope, comparisons, text matching   (thinking)
  G4 calculations + ratios       (thinking OFF, user decision)
Each group writes only its own items. Code keeps the decision log: settled items are LOCKED, guess items PROVISIONAL;
later groups get the log as given facts plus the unlock rules (Codex proposal). A group may ask to reopen a decision in
"conflicts" with four parts; code accepts it only when the evidence is copied exactly from the question/evidence, a
schema column description or a run_sql result seen in this question. At most one reopen (R, thinking) and one fix round
after the code checks (thinking) per question. Code then joins the items into the usual {"answer", "items"} spec, so
the SQL step, the decider and the final checks are unchanged. Needs --lean-spec --checks-v2 --follow-given.
"""
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import spec as S
from .agent import run_sql
from .common import (cached_input_tokens, column_descriptions, execute, format_result, invoke_with_retry, message_text,
                     official_question_block)
from .decide import quote_exact

GROUPS = [
    ("G1", True, "the OUTPUT and the COUNTING UNIT: which values are returned (one column per value, in which order, as "
                 "stored or in another form), one row or many, ordering, ties and limits; what is counted, summed or "
                 "averaged, whether one stored row is exactly one such unit after the joins needed, and whether one row "
                 "per entity has to be picked. Answer self-check questions 1 and 2 here. Also give the \"answer\" part."),
    ("G2", True, "the COLUMNS and the JOINS: which stored column holds each requested value and each term of the "
                 "question, and how the tables are joined (and whether rows without a match are kept)."),
    ("G3", True, "the FILTERS, their SCOPE, the COMPARISONS and TEXT MATCHING: each filter with its column and its value "
                 "written as stored (as checked with run_sql), exact or partial text match, cells holding lists, NULL and "
                 "blank values; for each filter which rows or entities it applies to (the whole answer or one part of a "
                 "calculation); the direction of each comparison, inclusive or not, \"only\" or \"at least\". Answer "
                 "self-check questions 3 and 5 here."),
    ("G4", False, "the CALCULATIONS and RATIOS: for each ratio or percentage what is divided by what, scaling, rounding, "
                  "and whether a stored copy is used as stored or computed from its parts. Answer self-check question 4 "
                  "here. If the question has no calculation, write no items."),
]

UNLOCK_RULES = """UNLOCK RULES:
A decision marked LOCKED must not be reconsidered unless new evidence is presented.
To challenge one, add an entry to "conflicts" with all four parts:
1. target: which locked decision (for example "G1#2");
2. evidence: the new information, copied exactly (a whole question or evidence sentence, a schema description, or a line of a run_sql result) that was not considered when the decision was made;
3. conflict: why this evidence contradicts the decision or one of its assumptions;
4. impact: which part of the SQL must change.
If any part cannot be given, keep the decision LOCKED and continue with your own points.
Do not treat uncertainty, alternative readings, or repeated self-checking as new evidence.
A PROVISIONAL (guess) decision may be updated the same way."""

GROUP_REQUEST = """Now decide only {points}
Do not decide the other points; they are decided in separate steps.
{locked}
Reply with a ```json block holding only your items (in the item format given above, with sources and status):
{{{answer}"items": [...], "conflicts": [{{"target": "...", "evidence": "...", "conflict": "...", "impact": "..."}}]}}
Leave "conflicts" empty when you challenge nothing."""

REOPEN_REQUEST = """The decision {target} is reopened because of this evidence, which code found in what is given:
evidence: {evidence}
conflict: {conflict}
impact: {impact}
Decide {target} again with this evidence. Reply with a ```json block {{"items": [<the item or items that replace {target}>]}}."""


def _lock_lines(log: list) -> str:
    if not log:
        return ""
    lines = [f"{g}#{n} ({it.get('kind')}, {'LOCKED' if it.get('status') == 'settled' else 'PROVISIONAL'}): "
             f"{it.get('decision')}" for g, n, it in log]
    return "\nDECISIONS ALREADY MADE (given; LOCKED ones must not be reconsidered):\n" + "\n".join(lines) + "\n\n" + UNLOCK_RULES + "\n"


def _parse_group(text: str):
    for b in reversed(re.findall(r"```json\s*(.*?)```", text or "", re.S)):
        try:
            d = json.loads(b)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and isinstance(d.get("items"), list):
            return d
    return None


def _evidence_ok(ev: str, q: dict, schema: str, tool_texts: list) -> str | None:
    """Where the evidence is found word for word, or None."""
    ev = (ev or "").strip()
    if len(ev) < 3:
        return None
    if quote_exact(ev, official_question_block(q)):
        return "question"
    if any(quote_exact(ev, d) for d in column_descriptions(schema).values() if d):
        return "schema"
    if any(quote_exact(ev, t) for t in tool_texts):
        return "run_sql"
    return None


def build_lock(llm, writer, q: dict, checks_v2: bool = True, given: bool = True) -> dict:
    assert checks_v2 and given, "--decision-lock is written for --checks-v2 --follow-given"
    text, schema = S.spec_prompt(q, True, False, "plain", checks_v2, given)   # the lookup-phase prompt of plain
    msgs = [HumanMessage(text)]
    llm_t = llm.bind_tools([run_sql])
    usage, tool_texts = [], []
    used = tool_rounds = 0

    def call(model, stage: str, with_tools: bool = False):
        r = invoke_with_retry(model, msgs)
        u = r.usage_metadata or {}
        cached = cached_input_tokens(r)
        with S._tok_lock:
            S.TOKENS["input"] += u.get("input_tokens", 0)
            S.TOKENS["cached_input"] += cached or 0
            S.TOKENS["output"] += u.get("output_tokens", 0)
        usage.append({"input_tokens": u.get("input_tokens", 0), "cached_input_tokens": cached,
                      "output_tokens": u.get("output_tokens", 0),
                      "reasoning_chars": len((r.additional_kwargs or {}).get("reasoning_content") or ""),
                      "tool_calls": len(r.tool_calls or []), "with_tools": with_tools,
                      "writer": model is writer, "stage": stage})
        msgs.append(r)
        return r

    # 0. lookups (thinking, tools), until DONE / no tool call or the round cap
    while used < S.MAX_TOOLS and tool_rounds < S.MAX_TOOL_ROUNDS:
        r = call(llm_t, "lookup", True)
        if not (isinstance(r, AIMessage) and r.tool_calls):
            break
        for tc in r.tool_calls:
            res = format_result(*execute(q["db_id"], str((tc.get("args") or {}).get("query") or ""), S.TOOL_TIMEOUT_S, 20))
            tool_texts.append(res)
            msgs.append(ToolMessage(content=res, tool_call_id=tc["id"]))
            used += 1
        tool_rounds += 1

    # G1..G4: each group decides only its points; the log of earlier groups is given as locked facts
    log, answer, conflicts, group_notes = [], None, [], {}
    for g, thinking, points in GROUPS:
        req = GROUP_REQUEST.format(points=points, locked=_lock_lines(log),
                                   answer='"answer": {"columns": [...], "rows": "one" or "many", "order": "..."}, '
                                          if g == "G1" else "")
        msgs.append(HumanMessage(req))
        model = llm if thinking else writer
        d = _parse_group(message_text(call(model, g).content))
        if d is None:   # one retry with the parse error, like the other modes
            msgs.append(HumanMessage(f"Your ```json block could not be read ({S.spec_parse_error(message_text(msgs[-1].content))}). "
                                     "Write it again in the format asked."))
            d = _parse_group(message_text(call(model, g).content))
        if d is None:
            group_notes[g] = "unreadable"
            continue
        if g == "G1" and isinstance(d.get("answer"), dict):
            answer = d["answer"]
        for k, it in enumerate([x for x in d["items"] if isinstance(x, dict)], 1):
            log.append((g, k, it))
        for c in d.get("conflicts") or []:
            if isinstance(c, dict):
                conflicts.append({**c, "from": g})

    # code checks the conflicts; the first one with all four parts and verified evidence reopens its target (R)
    reopened = []
    for c in conflicts:
        target = str(c.get("target") or "")
        m = re.fullmatch(r"(G[1-4])#(\d+)", target.strip())
        parts_ok = all(str(c.get(k) or "").strip() for k in ("target", "evidence", "conflict", "impact"))
        where = _evidence_ok(str(c.get("evidence") or ""), q, schema, tool_texts) if parts_ok else None
        idx = next((i for i, (g, n, _) in enumerate(log) if m and g == m.group(1) and n == int(m.group(2))), None)
        c["accepted"] = bool(parts_ok and where and idx is not None and not reopened)
        c["verified_by"] = where
        if not c["accepted"]:
            continue
        msgs.append(HumanMessage(REOPEN_REQUEST.format(target=target, evidence=c["evidence"], conflict=c["conflict"],
                                                       impact=c["impact"])))
        d = _parse_group(message_text(call(llm, "R").content))
        if d is not None:
            new_items = [x for x in d["items"] if isinstance(x, dict)]
            g0, n0, _ = log[idx]
            log[idx:idx + 1] = [(g0, n0, it) for it in new_items[:1]] + [(g0, f"{n0}+{j}", it) for j, it in enumerate(new_items[1:], 1)]
            reopened.append({"target": target, "replaced_with": len(new_items)})

    # assemble the usual specification
    spec = {"answer": answer or {"columns": [], "rows": "many", "order": "none"}, "items": [it for _, _, it in log]}
    S.strip_data_ranks(spec)
    flags0 = S.check(q, schema, spec, checks_v2, given)
    patched, patch_notes = False, []
    if flags0:   # one fix round, same keyed patch format as the other split modes, thinking model
        msgs.append(HumanMessage("A check of your specification found these problems (item numbers count all items of "
                                 "G1..G4 in order):\n" + "\n".join(f"{i}. {it.get('decision')}" for i, it in enumerate(spec["items"], 1))
                                 + "\n- " + "\n- ".join(flags0) + S.fix_request(True, False, True, given)))
        got = S.apply_patch(spec, message_text(call(llm, "fix").content))
        if got:
            spec, patch_notes = got
            S.strip_data_ranks(spec)
            patched = True
    return {"spec": spec, "flags_first": flags0, "flags": S.check(q, schema, spec, checks_v2, given),
            "checks_v2": checks_v2, "given": given, "decide_once": False, "decision_lock": True,
            "lock_log": [{"group": g, "n": n, "status": it.get("status")} for g, n, it in log],
            "conflicts": conflicts, "reopened": reopened, "group_notes": group_notes,
            "tool_calls": used, "tool_rounds": tool_rounds, "lean": True, "patched": patched,
            "patch_notes": patch_notes, "patch_fallback": False, "usage": usage,
            "numbered": False, "write_mode": "decision_lock", "early_spec": False,
            "reasoning_effort": (getattr(llm, "extra_body", None) or {}).get("reasoning_effort"),
            "sentence_units": None,
            "messages": [{"role": type(m).__name__, "content": message_text(m.content),
                          "reasoning": (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")}
                         for m in msgs[1:]]}
