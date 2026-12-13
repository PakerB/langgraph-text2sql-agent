"""Specification: understand each question ONCE, before any SQL is written; code checks what code can check.

1. The model (DeepSeek Flash, thinking) reads the question, evidence, the schema with the semantic layer and the
   reading rules, may call run_sql (at most MAX_TOOLS times), and returns a JSON specification:
     answer: output columns, one row or many, ordering;
     items:  one decision per item (column, filter, counting unit, calculation, matching, join, output, order), each
             with a short SQL fragment, the columns and filter values it uses, the sentences that decide it with their
             rank, and status settled / open (with the other readings).
   Five self-check questions (SELF_CHECKS) must each be answered as an item.
2. Code checks:
   C1 every quoted question/evidence sentence occurs verbatim in the question or evidence (decide.quote_exact);
   C2 every column named exists in the schema;
   C3 every filter value (=, IN, LIKE) occurs in the data;
   C4 no filter rests only on a rank-4 context phrase;
   C5 a schema description or data fact (kind "data") is never rank 1;
   C6 a settled filter or calculation has a question/evidence sentence of rank 1-3 behind it.
   Problems are sent back once for a fix; what remains is kept in "flags" and shown to the SQL writers.
3. --lean-spec (2026-12-07, cost cut; off by default so earlier runs stay reproducible):
   a. data sources carry no rank (ranks 1-4 are defined only for question/evidence sentences); code drops any rank a
      data source still has, so C5 cannot fire;
   b. after the check, the model sends only the items it changes ({"fix", "add", "remove", "answer"}), merged by code;
   c. at most MAX_TOOL_ROUNDS replies may call tools; independent lookups go together in one reply. MAX_TOOLS unchanged.
   Every model call's tokens (input, cached input, output) are logged in "usage", with or without --lean-spec.
4. Further cost cuts (2026-12-08; both need --lean-spec, both off by default). On run D the reply that writes the
   specification was 71% of the money, its thinking alone ~46%:
   a. --write-mode plain|brief: the replies that call run_sql keep thinking; when lookups end (DONE or the round cap)
      a separate call with thinking OFF and no tools writes the specification (brief: after a Reading section of at
      most 6 lines) and any later fix. No tools on that call, so DeepSeek ignores the earlier reasoning_content.
      understand: between the lookups and the writer, a thinking call without tools writes the reading decisions as
      plain text (no JSON, no quoting); the writer turns them into the specification.
   b. --numbered-sentences: the question/evidence is also given as numbered sentences; sources cite
      {"sentences": [n, ...], "rank": r}; code puts the sentences back (kind, text) before the checks, so C1-C6, the
      fix step and the generation block see the same fields as before.
5. --checks-v2 (2026-12-08, needs --lean-spec; off by default so earlier runs and their flags stay reproducible). Every
   flag of the first specifications of run D was read by hand; only C1 caught real errors (3/3), so C4-C6 are dropped
   and C2/C3 are fixed. C3: all 74 flags were false (none was a wrong value):
   a. 30: an IN list written as one string "('a','b')" was cut at the commas with its brackets kept -> the list is
      now read as SQL literals;
   b. 38: "op" allowed only =, IN, LIKE, so the model put "> 1000", BETWEEN, IS NULL... into "value" -> the format
      allows < <= > >= BETWEEN IS NULL IS NOT NULL; C3 checks literals of =, IN and LIKE only;
   c. 5: the value is compared with an expression of the column (LOWER(...), ',' || col || ',') while C3 compared it
      with the raw column -> an optional "expr" says what the value is compared with, and C3 runs the comparison on
      that expression (read-only, the column's own table, no sub-query). An expr that does not run is flagged.
   d. C2: 42/44 flags were false: the model listed output aliases, expressions, "*" and rowid as columns -> the format
      asks for the stored table.column the item reads; rowid and "*" are not flagged (SQLite has them on every table).
   e. C4 (9/9 false: items that say NOT to filter), C5 (cannot fire: data sources carry no rank) and C6 (0 real
      errors in 16 flags: NULL/blank exclusions and CAST are data facts, not sentences) are not run.
   C1 is unchanged.
6. --follow-given (2026-12-09, the user's decisions after reading the 563 rank deliberations of run D; needs
   --lean-spec, written for the run-D setting, off by default so earlier runs stay reproducible):
   a. what the question, the evidence and the schema descriptions say is followed as written; the ranks are used only
      when two of them contradict each other, and the decision says which one is followed and why;
   b. sentences are still quoted whole; sources carry no rank (so C4-C6, which read ranks, are not run);
   c. status is settled (what is given decides it) or guess (nothing given decides it: the model reads the question
      again and chooses); no "open", no alternatives;
   d. the last sentence of RANKS ("a schema description is not rank 1 ...") is replaced (reading_rules.RANKS_GIVEN):
      a schema description stands with the question and the evidence; the more specific meaning is the stronger one;
   e. the SQL step (generation_block) follows every item, guess items included, and does not decide them again;
   f. the SQL step's own Reading section (agent.READING_RULES_GIVEN) quotes whole sentences without ranks; ranks only
      when two sources contradict. The decider of the generation checks gets RANKS_GIVEN too ("the same rules the SQL
      writers followed"). run.py passes the record's "given" on as q["_follow_given"].
   g. (same day, second round) a schema description is a source of its own: kind "schema" with its table.column,
      not checked by any code check (a C1 check of these quotes was dropped on 2026-12-09: on the first run its 117
      flags in 61 questions changed no decision, only the wording, and cost the fix rounds); the fix request asks for schema
      descriptions quoted exactly; DATA_RULES_GIVEN / WORDS_GIVEN and the stored-copy data fact name schema
      descriptions next to the question and the evidence; the SQL step may also cite a schema description when it does
      not follow an item.
   h. the decider of the generation checks (decide.PROMPT_GIVEN) sees the schema and the specification, follows the
      item that decides a point (status "item", acted on like a quote), may quote a schema description, and answers
      "guess" instead of "open" (the code default stays: SQL as written, stored copies recomputed). The ask-back
      messages for absent values and NULL join keys (final_checks._given) say the same.
Writes <out>/specs.jsonl one question at a time; re-running continues; an API error stops the run cleanly.

    python -m text2sql_agent.spec --ids 0,46 --out runs/spec__deepseek-flash
"""
import argparse
import copy
import json
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .agent import annotate_semantic, run_sql
from .common import (DEFAULT_MODEL, RICH_SCHEMA_DIR, TOOL_TIMEOUT_S, cached_input_tokens, db_path,
                     execute, format_result, invoke_with_retry, load_questions, make_llm, message_text, official_question_block)
from .decide import quote_exact
from .reading_rules import DATA_RULES, DATA_RULES_GIVEN, RANKS, RANKS_GIVEN, WORDS, WORDS_GIVEN

MAX_TOOLS = 6
MAX_TOOL_ROUNDS = 2        # --lean-spec only: how many replies may call tools
SEMANTIC_FILE = "semantic_layer_spec.json"
TOKENS = {"input": 0, "cached_input": 0, "output": 0}
_tok_lock = threading.Lock()

SPEC_PROMPT = """You are reading a text-to-SQL question on a SQLite database BEFORE anyone writes SQL. Your job is to write down how the question must be understood, as a specification that SQL writers and checkers will follow. Do not write the final SQL.

Database schema (with data facts):
{schema}

Question (the line before it, if any, is evidence explaining meanings):
{question}

{ranks}

{data_rules}

You may call run_sql (at most {max_tools} times) to look at stored values, formats and relationships. Check every value you will filter on.

Write the specification as items. One item per decision that the SQL must get right: which column holds each requested value, each filter, what is counted once (the counting unit), each calculation, how text values are matched, how tables are joined (and whether rows without a match are kept), the output columns and their format, ordering, ties and limits. For each item give the sources that decide it: quote question and evidence sentences WHOLE (never fragments) with their rank; a data fact or something you saw with run_sql has kind "data". Mark an item "open" only when two readings are supported by sources of the same strength; give the other readings as alternatives. Do not invent conditions that no source asks for.

End your last reply with the specification in a ```json block:
{{"answer": {{"columns": ["<what each output column holds, in order>"], "rows": "one" or "many", "order": "<ordering or none>"}},
 "items": [{{"kind": "column|filter|count|calculation|match|join|output|order|other",
            "decision": "<plain instruction>",
            "sql": "<short SQL fragment>",
            "columns": ["table.column", ...],
            "values": [{{"column": "table.column", "op": "=|IN|LIKE", "value": "<value or pattern>"}}],
            "sources": [{{"kind": "question|evidence|data", "text": "<whole sentence, or the data fact>", "rank": 1}}],
            "status": "settled" or "open",
            "alternatives": ["<other reading>", ...]}}]}}"""

# Self-check questions, drawn from the error kinds code cannot detect (filters, logic, denominators) and from output
# shape and counting unit. They are questions about the question, not "if word X then do Y".
SELF_CHECKS = """
Your items must also answer each of these questions, each as its own item with the sentences that decide it (or "open" when no sentence decides it):
1. Output: which values are returned, one column per value, in which order; one row or many.
2. Counting unit: what is counted, summed or averaged, and whether one stored row is exactly one such unit after the joins needed.
3. Filter scope: for each filter, which rows or entities it applies to (the whole answer, or only one part of a calculation).
4. Ratios: for each ratio or percentage, what is divided by what.
5. Comparisons: the direction of each comparison (more or less, before or after, inclusive or not), and whether the question means "only" or "at least"."""

# --lean-spec: the three sentences of SPEC_PROMPT that change (everything else is identical).
_LEAN_REPLACE = [
    ("You may call run_sql (at most {max_tools} times) to look at stored values, formats and relationships. "
     "Check every value you will filter on.",
     "You may call run_sql (at most {max_tools} times in total, in at most {max_rounds} replies) to look at stored "
     "values, formats and relationships. Put every lookup that does not depend on another lookup's result into your "
     "first reply, as several run_sql calls at once; use a later reply only for lookups that depend on what earlier "
     "ones returned. Check every value you will filter on."),
    ('a data fact or something you saw with run_sql has kind "data".',
     'a data fact or something you saw with run_sql has kind "data" and no rank (ranks are only for question and '
     'evidence sentences).'),
    ('"sources": [{{"kind": "question|evidence|data", "text": "<whole sentence, or the data fact>", "rank": 1}}],',
     '"sources": [{{"kind": "question|evidence", "text": "<whole sentence>", "rank": 1}}, '
     '{{"kind": "data", "text": "<the data fact>"}}],'),
]


def _lean_prompt() -> str:
    p = SPEC_PROMPT
    for old, new in _LEAN_REPLACE:
        assert p.count(old) == 1, old
        p = p.replace(old, new)
    return p


SPEC_PROMPT_LEAN = _lean_prompt()

FIX_REQUEST = ("\nFix them (quote whole sentences exactly; use real columns and stored values; a context phrase is never a "
               "filter; a schema description is not rank 1), then write the whole specification again in a ```json block.")
FIX_REQUEST_LEAN = ("\nFix them (quote whole sentences exactly; use real columns and stored values; a context phrase is never "
                    "a filter; a schema description is not rank 1). Then reply with a ```json block holding only what you "
                    'change: {"fix": [{"n": <item number>, ...the whole corrected item...}], "add": [<new items>], '
                    '"remove": [<item numbers>], "answer": <only if the answer part changes>}. The item number is the '
                    'number after "mục" above. Items you do not mention stay as they are.')
# --lean-spec: sent when a fix in the reply has no usable item number (seen on 14/180 dev questions, 2026-12-07);
# falls back to the original whole rewrite.
REWRITE_AFTER_BAD_PATCH = ("Your reply did not give a valid item number \"n\" for every fixed item, so the fixes could not "
                           "be applied. Write the whole specification again in a ```json block, with the problems fixed.")

# --numbered-sentences (2026-12-08, cost cut; needs --lean-spec): code numbers the question/evidence sentences, the
# model cites numbers instead of copying sentences, code puts the sentences back (expand_sentence_refs).
_NUMBERED_REPLACE = [
    ("quote question and evidence sentences WHOLE (never fragments) with their rank;",
     "cite question and evidence sentences by their numbers (the numbered list after the question), with their rank;"),
    ('"sources": [{{"kind": "question|evidence", "text": "<whole sentence>", "rank": 1}}, ',
     '"sources": [{{"sentences": [<sentence numbers>], "rank": 1}}, '),
]
NUMBERED_INTRO = "\n\nThe same text split into numbered sentences (cite these numbers in sources):\n"
# --numbered-sentences / --write-mode plain|brief: the fixed items are keyed by their number, so the number cannot be
# left out (smoke test 2026-12-08: the thinking-off writer left "n" out in 2/2 fixes, forcing a whole rewrite).
# --checks-v2: the "values" line of the format (same text in SPEC_PROMPT and SPEC_PROMPT_LEAN).
_VALUES_V1 = '"values": [{{"column": "table.column", "op": "=|IN|LIKE", "value": "<value or pattern>"}}],'
_VALUES_V2 = ('"values": [{{"column": "table.column", "expr": "<only if the value is compared with an expression of '
              'the column, e.g. LOWER(table.column); else omit>", "op": "=|IN|LIKE|<|<=|>|>=|BETWEEN|IS NULL|IS NOT NULL", '
              '"value": "<the literal as in the SQL; a list for IN and BETWEEN; omit for IS NULL / IS NOT NULL>"}}],')
# --checks-v2: the "columns" line of the format.
_COLUMNS_V1 = '"columns": ["table.column", ...],'
_COLUMNS_V2 = '"columns": ["<stored table.column this item reads; not output names, aliases or expressions>", ...],'
C3_OPS = ("=", "IN", "LIKE")                     # ops whose literals C3 looks up in the data
V2_OPS = C3_OPS + ("<", "<=", ">", ">=", "BETWEEN", "IS NULL", "IS NOT NULL")
_FIX_LIST = '{"fix": [{"n": <item number>, ...the whole corrected item...}]'
_FIX_KEYED = '{"fix": {"<item number>": {...the whole corrected item...}}'
assert FIX_REQUEST_LEAN.count(_FIX_LIST) == 1


# --follow-given (2026-12-09, user decisions; needs --lean-spec, off by default so earlier runs stay reproducible):
# what the question, evidence and schema say is followed as written; the ranks are used only when two sources
# contradict each other (the reason goes in "decision"); no rank on each source; status settled / guess (no "open").
_GIVEN_REPLACE = [
    ('quote question and evidence sentences WHOLE (never fragments) with their rank; a data fact or something you saw '
     'with run_sql has kind "data" and no rank (ranks are only for question and evidence sentences). Mark an item '
     '"open" only when two readings are supported by sources of the same strength; give the other readings as '
     'alternatives.',
     'quote question and evidence sentences WHOLE (never fragments); a column description or "value meaning" of the '
     'schema (not its "data facts") has kind "schema", with its table.column and the description copied exactly as '
     'written; a data fact or something you saw with run_sql '
     'has kind "data". Follow what the question, the evidence and the schema descriptions say, as written. Only when '
     'two of them contradict each other, use the ranks above to choose, and say in the decision which one you follow '
     'and why. Mark an item "settled" when what is given decides it, including a contradiction you resolved with the '
     'ranks. When nothing given decides it, read the question '
     'again, choose the reading you think it means, and mark the item "guess".'),
    ('"sources": [{{"kind": "question|evidence", "text": "<whole sentence>", "rank": 1}}, ',
     '"sources": [{{"kind": "question|evidence", "text": "<whole sentence>"}}, '
     '{{"kind": "schema", "column": "table.column", "text": "<the description, as written>"}}, '),
    ('"status": "settled" or "open",\n            "alternatives": ["<other reading>", ...]}}]}}',
     '"status": "settled" or "guess"}}]}}'),
]
_GIVEN_SELF_CHECKS = ('with the sentences that decide it (or "open" when no sentence decides it):',
                      'with the sentences or schema descriptions that decide it (or "guess" when nothing given decides '
                      'it):')
_FIX_SCHEMA = "; a schema description is not rank 1"
_FIX_QUOTE = ("quote whole sentences exactly", "quote whole sentences and schema descriptions exactly")
# The data fact of a stored copy (spec semantic layer) names who may give another formula; with --follow-given a
# schema description stands with the question and the evidence there too.
_FACT_GIVEN = ("(if the question or evidence gives its own formula",
               "(if the question, the evidence or a schema description gives its own formula")


def fix_request(lean: bool, numbered: bool, split: bool, given: bool = False) -> str:
    if given:
        # split (--write-mode plain, allowed with --follow-given since 2026-12-09): the thinking-off writer fixes by
        # item-number keys, as in plain runs without the flag.
        assert lean and not numbered and FIX_REQUEST_LEAN.count(_FIX_SCHEMA) == 1
        assert FIX_REQUEST_LEAN.count(_FIX_QUOTE[0]) == 1
        t = FIX_REQUEST_LEAN.replace(_FIX_LIST, _FIX_KEYED) if split else FIX_REQUEST_LEAN
        return t.replace(_FIX_SCHEMA, "").replace(*_FIX_QUOTE)
    if not (numbered or split):
        return FIX_REQUEST_LEAN if lean else FIX_REQUEST
    t = FIX_REQUEST_LEAN.replace(_FIX_LIST, _FIX_KEYED)
    return t.replace("quote whole sentences exactly;", "cite sentences by their numbers;") if numbered else t

# --write-mode plain|brief (2026-12-08, cost cut; needs --lean-spec): the replies that call run_sql keep thinking;
# the reply that writes the specification (and any later fix) is a separate call with thinking off and no tools.
_WRITE_MARKER = "End your last reply with the specification in a ```json block:"
LOOKUP_PHASE = ("Work in two steps. Step 1: look up data. In each reply of step 1 call run_sql only; do not write the "
                "specification yet. When you need no more lookups, reply with just the word DONE. Step 2: you will then "
                "be asked to write the specification in a ```json block:")
WRITE_REQUEST = {
    "plain": "Now write the specification in a ```json block, in the format given above, with an item for each of the "
             "self-check questions.",
    "brief": "Now, before the ```json block, write a short Reading section of at most 6 lines: each point where the "
             "question or evidence can be read in more than one way, the reading you choose, and the sentence that "
             "decides it. Then write the specification in a ```json block, in the format given above, with an item for "
             "each of the self-check questions.",
    "understand": "Now write the specification in a ```json block, in the format given above. Turn each of your reading "
                  "decisions into items, with the same choices and the same sentences; do not change a decision.",
}
# --write-mode understand (2026-12-08): plain/brief lost 13-16 questions vs run D (thinking-off writer chose quickly on
# points like counting per card name vs per row). Here a thinking call without tools decides how the question must
# be read, as a plain list (no JSON, no quoting); then the thinking-off writer only turns that list into JSON.
UNDERSTAND_REQUEST = ("Before the specification, decide how the question must be read. Write a list, one line per "
                      "decision the SQL must get right: the point, the reading you choose, and the sentences (or data "
                      "facts) that decide it; mark a point open only when two readings are supported by sources of the "
                      "same strength, and give both. Answer each of the self-check questions in it. Plain text only: do "
                      "not write the specification or any JSON yet.")
# --follow-given + --write-mode understand (2026-12-09, user asked to try understand on 10 questions): same request in
# the follow-given terms (settled / guess, ranks only on a contradiction, schema descriptions are sources).
# --decide-once (2026-12-09, user asked to try it on 10 questions): in a hand reading of 6 run-D thinkings ~32% went back to
# points already decided without changing them and ~38% drafted the specification before writing it again. Generic
# instruction, not tied to any question; the model may still reopen a decision when it names new evidence.
DECIDE_ONCE = ("While you think, decide each point once. Before you reconsider a decision you already made, name the new "
               "evidence that challenges it (a sentence, a schema description, a data fact, or another of your decisions "
               "that contradicts it) and say why the earlier reasoning is not enough; if there is no new evidence, do not "
               "reconsider it. Do not draft the specification or its JSON in your reasoning: write it once, in your reply.")
UNDERSTAND_REQUEST_GIVEN = ("Before the specification, decide how the question must be read. Write a list, one line per "
                            "decision the SQL must get right: the point, the reading you choose, and the sentences, "
                            "schema descriptions or data facts that decide it, copied exactly. Rank sources only when "
                            "two of them contradict each other. Mark a point settled when what is given decides it, "
                            "guess when nothing given decides it. Answer each of the self-check questions in it. Plain "
                            "text only: do not write the specification or any JSON yet.")


def sentence_units(q: dict) -> list[tuple[str, str]]:
    """[(kind, sentence)] of the evidence then the question; a sentence ends at . ? ! followed by a capital/digit/quote,
    or at a line break. Checked on run D (2026-12-08): 97% of the 2,642 quoted sentences are exactly one or several
    consecutive units."""
    out = []
    for kind, text in (("evidence", q.get("evidence") or ""), ("question", q["question"])):
        for u in re.split(r"(?<=[.?!])\s+(?=[A-Z0-9\"'(])|\n", text):
            if u.strip():
                out.append((kind, u.strip()))
    return out


def numbered_text(units: list[tuple[str, str]]) -> str:
    return "\n".join(f"{k}. ({kind}) {s}" for k, (kind, s) in enumerate(units, 1))


def expand_sentence_refs(spec: dict, units: list[tuple[str, str]]) -> None:
    """--numbered-sentences: turn {"sentences": [n, ...], "rank": r} into {"kind", "text", "rank", "sentences"} in
    place. kind is "evidence" when every cited sentence is evidence, else "question". A number outside the list gives
    a text that C1 reports. A source that already has a text is left as it is."""
    for it in spec.get("items") or []:
        for s in it.get("sources") or []:
            if not isinstance(s, dict) or "sentences" not in s or s.get("text"):
                continue
            refs = s["sentences"] if isinstance(s["sentences"], list) else [s["sentences"]]
            nums = [_item_number(x) for x in refs]
            if not nums or any(n is None or not 1 <= n <= len(units) for n in nums):
                s.setdefault("kind", "question")
                s["text"] = f"[số câu không có: {refs}]"
                continue
            s["kind"] = "evidence" if all(units[n - 1][0] == "evidence" for n in nums) else "question"
            s["text"] = " ".join(units[n - 1][1] for n in nums)
            # Every number names a real sentence, so C1 has nothing to check. (The joined text of non-adjacent
            # sentences is not one stretch of the question; checking it as a quote gave false C1 flags on 106/180
            # questions in the first full run, 2026-12-08.)
            s["cited_ok"] = True


def schema_columns(schema: str) -> dict:
    cols, t = {}, None
    for line in schema.split("\n"):
        m = re.match(r"CREATE TABLE `(.+)` \(", line)
        if m:
            t = m.group(1)
            cols[t.lower()] = set()
            continue
        m = re.match(r"    `(.+?)` ", line)
        if m and t:
            cols[t.lower()].add(m.group(1).lower())
    return cols


def parse_spec(text: str):
    blocks = re.findall(r"```json\s*(.*?)```", text or "", re.S)
    for b in reversed(blocks):
        try:
            d = json.loads(b)
            if isinstance(d, dict) and isinstance(d.get("items"), list):
                return d
        except json.JSONDecodeError:
            continue
    return None


def spec_parse_error(text: str) -> str:
    """Why parse_spec found no specification in text (for the retry request)."""
    blocks = re.findall(r"```json\s*(.*?)```", text or "", re.S)
    if not blocks:
        return "there is no ```json block"
    try:
        d = json.loads(blocks[-1])
    except json.JSONDecodeError as e:
        lines = blocks[-1].split("\n")
        line = lines[e.lineno - 1] if e.lineno - 1 < len(lines) else ""
        return f"JSON error: {e.msg} at line {e.lineno} column {e.colno}: {line[:120]!r}"
    return "the object has no \"items\" list" if isinstance(d, dict) else "the block is not a JSON object"


def strip_data_ranks(spec: dict) -> int:
    """--lean-spec: data sources carry no rank; drop any the model still wrote. Returns how many were dropped."""
    n = 0
    for it in spec.get("items") or []:
        for s in it.get("sources") or []:
            if isinstance(s, dict) and s.get("kind") == "data" and "rank" in s:
                del s["rank"]
                n += 1
    return n


def _item_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def apply_patch(spec: dict, text: str):
    """--lean-spec: merge a reply that lists only the changed items into spec.
    Returns (new spec, notes about ignored entries), or None when the reply holds no patch block (a whole
    specification with "items" is not a patch; parse_spec reads it). Item numbers refer to spec as sent to the check."""
    for b in reversed(re.findall(r"```json\s*(.*?)```", text or "", re.S)):
        try:
            d = json.loads(b)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict) or "items" in d or not any(k in d for k in ("fix", "add", "remove", "answer")):
            continue
        new = copy.deepcopy(spec)
        items, notes, size = new.get("items") or [], [], len(new.get("items") or [])
        fixes = d.get("fix") or []
        if isinstance(fixes, dict):          # {"3": {...item...}}: the number is the key
            fixes = [{**v, "n": k} if isinstance(v, dict) else v for k, v in fixes.items()]
        for e in fixes:
            n = _item_number(e.get("n")) if isinstance(e, dict) else None
            if n is not None and 1 <= n <= size:
                items[n - 1] = {k: v for k, v in e.items() if k != "n"}
            else:
                notes.append(f"fix ignored: {str(e)[:80]}")
        drop = set()
        for v in d.get("remove") or []:
            n = _item_number(v)
            if n is not None and 1 <= n <= size:
                drop.add(n)
            else:
                notes.append(f"remove ignored: {v!r}")
        items = [it for k, it in enumerate(items, 1) if k not in drop]
        for it in d.get("add") or []:
            if isinstance(it, dict):
                items.append(it)
            else:
                notes.append(f"add ignored: {str(it)[:80]}")
        new["items"] = items
        if isinstance(d.get("answer"), dict):
            new["answer"] = d["answer"]
        return new, notes
    return None


def _split(tc: str):
    tc = tc.strip().strip("`\"[]")
    if "." not in tc:
        return None, tc.lower()
    t, c = tc.split(".", 1)
    return t.strip("`\"[] ").lower(), c.strip("`\"[] ").lower()


_SQL_LIT = re.compile(r"'((?:[^']|'')*)'|\"((?:[^\"]|\"\")*)\"")


def literal_list(val) -> list:
    """--checks-v2: the literals of an IN / BETWEEN value. A JSON list is taken as it is; a string such as
    "('a','b')", "['a', 'b']" or "a, b" is read as SQL literals (quoted strings keep their commas)."""
    if isinstance(val, list):
        return [x for x in val if x is not None]
    s = str(val).strip()
    if len(s) >= 2 and s[0] + s[-1] in ("()", "[]"):
        s = s[1:-1].strip()
    if _SQL_LIT.search(s):
        return [a.replace("''", "'") if a or not b else b.replace('""', '"') for a, b in _SQL_LIT.findall(s)]
    return [x.strip() for x in s.split(",") if x.strip()]


def _one_literal(val):
    """--checks-v2: the value of an = / LIKE condition. The format asks for "the literal as in the SQL", so a value
    written as one quoted SQL string ('%abc%', 'O''Brien') is unquoted; anything else is taken as it is (no comma split).
    Found 2026-12-09 on the 2-question trial of --checks-v2: q35 wrote "'%1612590137943%'" and got a false C3 flag."""
    s = str(val).strip() if isinstance(val, str) else val
    if isinstance(s, str) and re.fullmatch(r"'(?:[^']|'')*'", s):
        return s[1:-1].replace("''", "'")
    return val


def _bare_expr(expr: str) -> str:
    """Drop table/alias prefixes (c.col, `t`.col) so the expression runs on the column's own table."""
    return re.sub(r"(?:\b[A-Za-z_]\w*|`[^`]+`|\"[^\"]+\"|\[[^\]]+\])\s*\.\s*(?=[A-Za-z_`\"\[])", "", expr)


def check_values_v2(conn, it: dict, tag: str, cols: dict) -> list[str]:
    """C3 for --checks-v2: literals of =, IN, LIKE exist in the data, compared through "expr" when given."""
    flags = []
    for v in it.get("values") or []:
        t, c = _split(str(v.get("column", "")))
        op, val, expr = str(v.get("op", "=")).upper().strip(), v.get("value"), v.get("expr")
        if not t or c not in cols.get(t, set()) or op not in C3_OPS or val is None:
            continue
        real_t = next(x for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if x[0].lower() == t)[0]
        real_c = next(x[1] for x in conn.execute(f'PRAGMA table_info("{real_t}")') if x[1].lower() == c)
        vals = literal_list(val) if op == "IN" else [_one_literal(val)]
        target = f'"{real_c}"'
        if expr:
            e = _bare_expr(str(expr))
            if re.search(r"\bselect\b|;", e, re.I):
                flags.append(f"C3 {tag}: expr {expr!r} phải là biểu thức của cột, không có truy vấn con")
                continue
            target = f"({e})"
        cmp = "LIKE" if op == "LIKE" else "="
        for x in vals:
            try:
                if conn.execute(f'SELECT 1 FROM "{real_t}" WHERE {target} {cmp} ? LIMIT 1', (x,)).fetchone() is None:
                    where = f"{expr} trên {real_t}" if expr else f"{real_t}.{real_c}"
                    flags.append(f"C3 {tag}: không có giá trị {x!r} trong {where} ({op})")
            except sqlite3.Error as err:
                if expr:
                    flags.append(f"C3 {tag}: expr {expr!r} không chạy được trên bảng {real_t}: {str(err)[:80]}")
                break
    return flags


def check(q: dict, schema: str, spec: dict, checks_v2: bool = False, given: bool = False) -> list[str]:
    """given (--follow-given): sources carry no rank, so C4-C6, which read ranks, are not run."""
    # The flag texts below are sent back to the model and shown in the generation prompt, so they are kept exactly as
    # they were when the reported results were produced (Vietnamese labels).
    text = official_question_block(q)
    cols = schema_columns(schema)
    flags = []
    conn = sqlite3.connect(f"file:{db_path(q['db_id']).as_posix()}?mode=ro", uri=True)
    try:
        for k, it in enumerate(spec.get("items") or []):
            tag = f"mục {k + 1} ({it.get('kind')}: {str(it.get('decision'))[:60]})"
            srcs = it.get("sources") or []
            for s in srcs:
                kind, rank = s.get("kind"), s.get("rank")
                if kind in ("question", "evidence") and not s.get("cited_ok") and not quote_exact(str(s.get("text", "")), text):
                    flags.append(f"C1 {tag}: câu trích không có trong đề/evidence: \"{str(s.get('text'))[:100]}\"")
                if not checks_v2 and kind == "data" and str(rank) == "1":
                    flags.append(f"C5 {tag}: mô tả cột / dữ kiện dữ liệu bị xếp hạng 1")
            for tc in it.get("columns") or []:
                t, c = _split(str(tc))
                ok = (c in cols.get(t, set())) if t else any(c in v for v in cols.values())
                if checks_v2 and c in ("rowid", "*") and (not t or t in cols):
                    ok = True
                if not ok:
                    flags.append(f"C2 {tag}: cột không có trong schema: {tc}")
            if checks_v2:
                flags += check_values_v2(conn, it, tag, cols)
            for v in ([] if checks_v2 else it.get("values") or []):
                t, c = _split(str(v.get("column", "")))
                op, val = str(v.get("op", "=")).upper(), v.get("value")
                if not t or c not in cols.get(t, set()) or val is None or op not in ("=", "IN", "LIKE"):
                    continue
                real_t = next(x for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if x[0].lower() == t)[0]
                real_c = next(x[1] for x in conn.execute(f'PRAGMA table_info("{real_t}")') if x[1].lower() == c)
                vals = val if isinstance(val, list) else ([x.strip().strip("'") for x in str(val).split(",")] if op == "IN" else [val])
                for x in vals:
                    sql = f'SELECT 1 FROM "{real_t}" WHERE "{real_c}" {"LIKE" if op == "LIKE" else "="} ? LIMIT 1'
                    try:
                        if conn.execute(sql, (x,)).fetchone() is None:
                            flags.append(f"C3 {tag}: không có giá trị {x!r} trong {real_t}.{real_c} ({op})")
                    except sqlite3.Error:
                        pass
            if checks_v2 or given:
                continue
            text_src = [s for s in srcs if s.get("kind") in ("question", "evidence")]
            ranks = [int(s.get("rank")) for s in text_src if str(s.get("rank")).isdigit()]
            if it.get("kind") == "filter" and ranks and min(ranks) == 4:
                flags.append(f"C4 {tag}: bộ lọc chỉ dựa trên cụm bối cảnh (hạng 4)")
            if it.get("status") == "settled" and it.get("kind") in ("filter", "calculation") and not [r for r in ranks if r <= 3]:
                if not (it.get("kind") == "filter" and ranks and min(ranks) == 4):
                    flags.append(f"C6 {tag}: không có câu đề/evidence hạng 1–3 làm căn cứ")
    finally:
        conn.close()
    return flags


def spec_prompt(q: dict, lean: bool = False, numbered: bool = False, write_mode: str = "thinking",
                checks_v2: bool = False, given: bool = False, decide_once: bool = False) -> tuple[str, str]:
    """(prompt, schema with data facts)."""
    schema = annotate_semantic((RICH_SCHEMA_DIR / f"{q['db_id']}.txt").read_text(encoding="utf-8"), q["db_id"],
                               SEMANTIC_FILE)
    template = SPEC_PROMPT_LEAN if lean else SPEC_PROMPT
    if checks_v2:
        assert template.count(_VALUES_V1) == 1 and template.count(_COLUMNS_V1) == 1
        template = template.replace(_VALUES_V1, _VALUES_V2).replace(_COLUMNS_V1, _COLUMNS_V2)
    if given:
        assert lean and not numbered and write_mode in ("thinking", "plain", "understand")   # plain, understand: 2026-12-09 trials
        for old, new in _GIVEN_REPLACE:
            assert template.count(old) == 1, old
            template = template.replace(old, new)
        schema = schema.replace(*_FACT_GIVEN)
    question = official_question_block(q)
    if numbered:
        for old, new in _NUMBERED_REPLACE:
            assert template.count(old) == 1, old
            template = template.replace(old, new)
        question += NUMBERED_INTRO + numbered_text(sentence_units(q))
    text = template.format(schema=schema, question=question, ranks=RANKS_GIVEN if given else RANKS,
                           data_rules=(DATA_RULES_GIVEN + "\n" + WORDS_GIVEN) if given else (DATA_RULES + "\n" + WORDS),
                           max_tools=MAX_TOOLS,
                           max_rounds=MAX_TOOL_ROUNDS)
    marker = "\n\nEnd your last reply with the specification"
    checks = SELF_CHECKS.replace(*_GIVEN_SELF_CHECKS) if given else SELF_CHECKS
    text = text.replace(marker, checks + marker, 1)
    if decide_once:
        assert lean and text.count(marker) == 1
        text = text.replace(marker, "\n" + DECIDE_ONCE + marker, 1)
    assert checks in text and (not given or checks != SELF_CHECKS)
    if write_mode != "thinking":
        assert text.count(_WRITE_MARKER) == 1
        text = text.replace(_WRITE_MARKER, LOOKUP_PHASE)
    return text, schema


def build(llm, q: dict, lean: bool = False, numbered: bool = False, write_mode: str = "thinking", writer=None,
          checks_v2: bool = False, given: bool = False, decide_once: bool = False) -> dict:
    """write_mode "thinking": one model does lookups and writes (original). "plain"/"brief": llm (thinking) only looks
    up data; writer (thinking off, no tools) writes the specification and any fix. "understand": as plain, but between
    the lookups and the writer a thinking call without tools writes the reading decisions as plain text.
    checks_v2: the "columns"/"values" format and the checks of section 5 of the module docstring."""
    text, schema = spec_prompt(q, lean, numbered, write_mode, checks_v2, given, decide_once)
    units = sentence_units(q) if numbered else None
    split = write_mode != "thinking"
    writing, early_spec = False, False
    msgs = [HumanMessage(text)]

    def start_writing():
        nonlocal writing
        if write_mode == "understand":
            msgs.append(HumanMessage(UNDERSTAND_REQUEST_GIVEN if given else UNDERSTAND_REQUEST))
            call(False)              # thinking model, no tools: the reading decisions
        msgs.append(HumanMessage(WRITE_REQUEST[write_mode]))
        writing = True
    llm_t = llm.bind_tools([run_sql])
    used, rounds, flags0, spec = 0, 0, [], None
    tool_rounds, usage, awaiting_patch, patched, patch_notes, patch_fallback = 0, [], False, False, [], False

    def call(with_tools: bool, use_writer: bool = False):
        r = invoke_with_retry(writer if use_writer else (llm_t if with_tools else llm), msgs)
        u = r.usage_metadata or {}
        cached = cached_input_tokens(r)
        with _tok_lock:
            TOKENS["input"] += u.get("input_tokens", 0)
            TOKENS["cached_input"] += cached or 0
            TOKENS["output"] += u.get("output_tokens", 0)
        usage.append({"input_tokens": u.get("input_tokens", 0), "cached_input_tokens": cached,
                      "output_tokens": u.get("output_tokens", 0),
                      "reasoning_chars": len((r.additional_kwargs or {}).get("reasoning_content") or ""),
                      "tool_calls": len(r.tool_calls or []), "with_tools": with_tools, "writer": use_writer})
        msgs.append(r)
        return r

    def tools_left() -> bool:
        return used < MAX_TOOLS and (not lean or tool_rounds < MAX_TOOL_ROUNDS)

    while True:
        r = call(tools_left() and not writing, use_writer=writing)
        if isinstance(r, AIMessage) and r.tool_calls:
            for tc in r.tool_calls:
                qsql = (tc.get("args") or {}).get("query") or ""
                msgs.append(ToolMessage(content=format_result(*execute(q["db_id"], str(qsql), TOOL_TIMEOUT_S, 20)),
                                        tool_call_id=tc["id"]))
                used += 1
            tool_rounds += 1
            if not tools_left():
                if split:
                    start_writing()
                else:
                    msgs.append(HumanMessage("You have used all tool calls. Write the specification now in a ```json block."))
            continue
        reply = message_text(r.content)
        if split and not writing:
            # The lookup step ended (DONE). Whatever it wrote, the specification is asked from the writer.
            early_spec = parse_spec(reply) is not None
            start_writing()
            continue
        new = None
        if awaiting_patch:
            got = apply_patch(spec, reply)
            if got:
                cand, notes = got
                patch_notes = patch_notes + notes
                if any(n.startswith("fix ignored") for n in notes) and rounds < 2:
                    # A fix without a usable item number cannot be placed: ask for the whole specification instead.
                    rounds += 1
                    awaiting_patch, patch_fallback = False, True
                    msgs.append(HumanMessage(REWRITE_AFTER_BAD_PATCH))
                    continue
                new, patched = cand, True
        if new is None:
            new = parse_spec(reply)
        if new is None and rounds < 2:
            rounds += 1
            again = "Write the specification as a ```json block in the format given above."
            if numbered or split:
                # Say what the parser found; without it the model (temperature 0) repeats the same block
                # (brief run 2026-12-08, q222: a stray "}" three times).
                again = f"Your ```json block could not be read ({spec_parse_error(reply)}). " + again
            msgs.append(HumanMessage(again))
            continue
        if new is None:
            if not lean:
                spec = None          # original behaviour: an unreadable last reply leaves no specification
            break                    # lean: keep the last readable specification
        spec = new
        awaiting_patch = False
        if numbered:
            expand_sentence_refs(spec, units)
        if lean:
            strip_data_ranks(spec)
        flags = check(q, schema, spec, checks_v2, given)
        if flags and rounds < 2 and not flags0:
            flags0 = flags
            rounds += 1
            msgs.append(HumanMessage("A check of your specification found these problems:\n- " + "\n- ".join(flags)
                                     + fix_request(lean, numbered, split, given)))
            awaiting_patch = lean
            continue
        break
    return {"spec": spec, "flags_first": flags0,
            "flags": check(q, schema, spec, checks_v2, given) if spec else ["không có bản đặc tả"], "checks_v2": checks_v2,
            "given": given, "decide_once": decide_once,
            "tool_calls": used, "tool_rounds": tool_rounds, "lean": lean, "patched": patched,
            "patch_notes": patch_notes, "patch_fallback": patch_fallback, "usage": usage,
            "numbered": numbered, "write_mode": write_mode, "early_spec": early_spec,
            "reasoning_effort": (getattr(llm, "extra_body", None) or {}).get("reasoning_effort"),
            "sentence_units": [list(u) for u in units] if numbered else None,
            "messages": [{"role": type(m).__name__, "content": message_text(m.content),
                          "reasoning": (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")}
                         for m in msgs[1:]]}


def _source_text(s: dict, lean: bool, given: bool = False) -> str:
    # given: no rank is shown, even one the model wrote against the format (the SQL step ranks only on contradiction).
    if given and s.get("kind") == "schema":
        return f"[schema {s.get('column')}] {str(s.get('text'))[:160]}"
    if given or (lean and s.get("kind") == "data" and "rank" not in s):
        return f"[{s.get('kind')}] {str(s.get('text'))[:160]}"
    return f"[{s.get('kind')} rank {s.get('rank')}] {str(s.get('text'))[:160]}"


def item_text(spec: dict, lean: bool = False, given: bool = False) -> str:
    lines = []
    for k, it in enumerate((spec or {}).get("items") or [], 1):
        src = " | ".join(_source_text(s, lean, given) for s in it.get("sources") or [])
        lines.append(f"{k}. ({it.get('kind')}, {it.get('status')}) {it.get('decision')}\n   sources: {src}")
    return "\n".join(lines) or "(no specification)"


def generation_block(spec: dict, flags: list, lean: bool = False, given: bool = False) -> str:
    """The block appended to the SQL-generation prompt (run.py --spec-from). All three strategies get the same one.
    lean (record made with --lean-spec): data sources are shown as [data], without a rank.
    given (record made with --follow-given): items are settled or guess, and every item is followed, guess included."""
    ans = (spec or {}).get("answer") or {}
    marks = ("items marked settled were decided by what the question, evidence and schema say; items marked guess were "
             "not, and the reader chose the reading after reading the question again" if given else
             "items marked settled were decided by the quoted sentences; items marked open were not")
    out = ["", "", "Specification of the question, written BEFORE any SQL by a reader who studied the question, the evidence "
           f"and the data ({marks}):",
           f"Answer: columns {ans.get('columns')}, rows {ans.get('rows')}, order {ans.get('order')}",
           item_text(spec, lean, given)]
    if flags:
        out.append("Code checks still found these problems in the specification: " + "; ".join(map(str, flags)))
    if given:
        out.append("Follow every item, settled and guess; do not decide a guess item again. If you do not follow an item, "
                   "quote in your Reading section the whole sentence of the question, the evidence or the schema "
                   "description that says otherwise.")
    else:
        out.append("Follow every settled item. If you do not follow a settled item, quote in your Reading section the whole "
                   "sentence of the question or evidence that says otherwise. Decide open items yourself from the question.")
    return "\n".join(out)


def load_specs(spec_dir) -> dict:
    """{question_id: record} from <spec_dir>/specs.jsonl."""
    out = {}
    for line in (Path(spec_dir) / "specs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["question_id"]] = r
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="comma-separated question_ids, or @file with one id per line or comma-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-thinking", action="store_true", help="ablation: build the specification without thinking")
    ap.add_argument("--lean-spec", action="store_true",
                    help="cost cut (2026-12-07): no rank on data sources, fix only changed items, at most MAX_TOOL_ROUNDS tool replies")
    ap.add_argument("--numbered-sentences", action="store_true",
                    help="cost cut (2026-12-08, needs --lean-spec): cite question/evidence sentences by number")
    ap.add_argument("--write-mode", choices=["thinking", "plain", "brief", "understand"], default="thinking",
                    help="cost cut (2026-12-08, needs --lean-spec): plain/brief = lookups with thinking, the specification "
                         "written by a call with thinking off (brief: a short Reading section before the json)")
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default=None,
                    help="DeepSeek reasoning_effort for the thinking calls of this step (default: not sent = API high)")
    ap.add_argument("--checks-v2", action="store_true",
                    help="2026-12-08, needs --lean-spec: checks after the hand audit of run D: C1 as before; C2 asks "
                         "for stored columns and accepts rowid/*; C3 reads IN lists as SQL literals, allows comparison "
                         "ops and an optional expr; C4-C6 not run")
    ap.add_argument("--decide-once", action="store_true",
                    help="2026-12-09 trial, needs --lean-spec: ask the model to decide each point once, reopen a decision "
                         "only on new evidence, and not draft the specification in its reasoning")
    ap.add_argument("--follow-given", action="store_true",
                    help="2026-12-09, needs --lean-spec (not with --numbered-sentences / --write-mode): follow what the "
                         "question, evidence and schema say as written; ranks only when two sources contradict; no rank "
                         "per source; status settled / guess; the SQL step follows guess items too")
    ap.add_argument("--decision-lock", action="store_true",
                    help="2026-12-09 trial (decision_lock.py), needs --lean-spec --checks-v2 --follow-given: the "
                         "specification is written by 4 group calls (G1-G3 thinking, G4 not), code locks settled "
                         "decisions and reopens one only on evidence it can verify")
    a = ap.parse_args()
    if a.decision_lock and not (a.lean_spec and a.checks_v2 and a.follow_given) or a.decision_lock and (
            a.write_mode != "thinking" or a.numbered_sentences or a.decide_once):
        ap.error("--decision-lock needs --lean-spec --checks-v2 --follow-given and no --write-mode / "
                 "--numbered-sentences / --decide-once")
    if (a.numbered_sentences or a.write_mode != "thinking" or a.checks_v2 or a.follow_given) and not a.lean_spec:
        ap.error("--numbered-sentences, --write-mode, --checks-v2 and --follow-given need --lean-spec")
    if a.follow_given and (a.numbered_sentences or a.write_mode not in ("thinking", "plain", "understand")):
        ap.error("--follow-given works with --write-mode thinking, plain or understand only, not with --numbered-sentences")
    if a.decision_lock:
        from .decision_lock import build_lock
    Q = {q["question_id"]: q for q in load_questions()}
    ids = sorted(parse_ids(a.ids))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "specs.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(l)["question_id"] for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} questions, {len(done)} done, {len(todo)} to go", flush=True)
    thinking = not a.no_thinking
    llm = make_llm(a.model, thinking=thinking, effort=a.reasoning_effort)
    writer = make_llm(a.model, thinking=False) if (a.write_mode != "thinking" or a.decision_lock) else None
    lock, stop = threading.Lock(), threading.Event()

    def run(i):
        if stop.is_set():
            return
        try:
            rec = {"question_id": i, "db_id": Q[i]["db_id"], "checks": True, "thinking": thinking,
                   **(build_lock(llm, writer, Q[i], a.checks_v2, a.follow_given) if a.decision_lock else
                      build(llm, Q[i], lean=a.lean_spec, numbered=a.numbered_sentences, write_mode=a.write_mode,
                            writer=writer, checks_v2=a.checks_v2, given=a.follow_given, decide_once=a.decide_once))}
        except Exception as e:  # noqa: BLE001
            stop.set()
            print(f"API ERROR at question {i}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        with lock:
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done.add(i)
            print(f"  q{i}: {len(rec['spec']['items']) if rec['spec'] else 0} items, {rec['tool_calls']} tool calls, "
                  f"{len(rec['flags_first'])} flags first, {len(rec['flags'])} left | {sum(1 for j in ids if j in done)}/{len(ids)}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, todo))
    if stop.is_set():
        print("Stopped on an API error; top up / wait, then run the same command again to continue.", flush=True)
        sys.exit(1)
    print(f"done; input tokens {TOKENS['input']:,} (cached {TOKENS['cached_input']:,}), output {TOKENS['output']:,}")


def parse_ids(arg: str) -> list[int]:
    """'1,2,3' or '@path' (file with ids separated by commas or newlines)."""
    text = Path(arg[1:]).read_text(encoding="utf-8") if arg.startswith("@") else arg
    return [int(x) for x in re.split(r"[,\s]+", text.strip()) if x]


if __name__ == "__main__":
    main()
