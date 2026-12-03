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
Writes <out>/specs.jsonl one question at a time; re-running continues; an API error stops the run cleanly.

    python -m text2sql_agent.spec --ids 0,46 --out runs/spec__deepseek-flash
"""
import argparse
import json
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .agent import annotate_semantic, run_sql
from .common import (DEFAULT_MODEL, RICH_SCHEMA_DIR, TOOL_TIMEOUT_S, db_path, execute, format_result,
                     invoke_with_retry, load_questions, make_llm, message_text, official_question_block)
from .decide import quote_exact
from .reading_rules import DATA_RULES, RANKS, WORDS

MAX_TOOLS = 6
SEMANTIC_FILE = "semantic_layer_spec.json"
TOKENS = {"input": 0, "output": 0}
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


def _split(tc: str):
    tc = tc.strip().strip("`\"[]")
    if "." not in tc:
        return None, tc.lower()
    t, c = tc.split(".", 1)
    return t.strip("`\"[] ").lower(), c.strip("`\"[] ").lower()


def check(q: dict, schema: str, spec: dict) -> list[str]:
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
                if kind in ("question", "evidence") and not quote_exact(str(s.get("text", "")), text):
                    flags.append(f"C1 {tag}: câu trích không có trong đề/evidence: \"{str(s.get('text'))[:100]}\"")
                if kind == "data" and str(rank) == "1":
                    flags.append(f"C5 {tag}: mô tả cột / dữ kiện dữ liệu bị xếp hạng 1")
            for tc in it.get("columns") or []:
                t, c = _split(str(tc))
                ok = (c in cols.get(t, set())) if t else any(c in v for v in cols.values())
                if not ok:
                    flags.append(f"C2 {tag}: cột không có trong schema: {tc}")
            for v in it.get("values") or []:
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


def spec_prompt(q: dict) -> tuple[str, str]:
    """(prompt, schema with data facts)."""
    schema = annotate_semantic((RICH_SCHEMA_DIR / f"{q['db_id']}.txt").read_text(encoding="utf-8"), q["db_id"],
                               SEMANTIC_FILE)
    text = SPEC_PROMPT.format(schema=schema, question=official_question_block(q), ranks=RANKS,
                              data_rules=DATA_RULES + "\n" + WORDS, max_tools=MAX_TOOLS)
    marker = "\n\nEnd your last reply with the specification"
    text = text.replace(marker, SELF_CHECKS + marker, 1)
    assert SELF_CHECKS in text
    return text, schema


def build(llm, q: dict) -> dict:
    text, schema = spec_prompt(q)
    msgs = [HumanMessage(text)]
    llm_t = llm.bind_tools([run_sql])
    used, rounds, flags0, spec = 0, 0, [], None

    def call(with_tools: bool):
        r = invoke_with_retry(llm_t if with_tools else llm, msgs)
        u = r.usage_metadata or {}
        with _tok_lock:
            TOKENS["input"] += u.get("input_tokens", 0)
            TOKENS["output"] += u.get("output_tokens", 0)
        msgs.append(r)
        return r

    while True:
        r = call(used < MAX_TOOLS)
        if isinstance(r, AIMessage) and r.tool_calls:
            for tc in r.tool_calls:
                qsql = (tc.get("args") or {}).get("query") or ""
                msgs.append(ToolMessage(content=format_result(*execute(q["db_id"], str(qsql), TOOL_TIMEOUT_S, 20)),
                                        tool_call_id=tc["id"]))
                used += 1
            if used >= MAX_TOOLS:
                msgs.append(HumanMessage("You have used all tool calls. Write the specification now in a ```json block."))
            continue
        spec = parse_spec(message_text(r.content))
        if spec is None and rounds < 2:
            rounds += 1
            msgs.append(HumanMessage("Write the specification as a ```json block in the format given above."))
            continue
        if spec is None:
            break
        flags = check(q, schema, spec)
        if flags and rounds < 2 and not flags0:
            flags0 = flags
            rounds += 1
            msgs.append(HumanMessage("A check of your specification found these problems:\n- " + "\n- ".join(flags)
                                     + "\nFix them (quote whole sentences exactly; use real columns and stored values; a context "
                                       "phrase is never a filter; a schema description is not rank 1), then write the whole "
                                       "specification again in a ```json block."))
            continue
        break
    return {"spec": spec, "flags_first": flags0, "flags": check(q, schema, spec) if spec else ["không có bản đặc tả"],
            "tool_calls": used,
            "messages": [{"role": type(m).__name__, "content": message_text(m.content),
                          "reasoning": (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")}
                         for m in msgs[1:]]}


def item_text(spec: dict) -> str:
    lines = []
    for k, it in enumerate((spec or {}).get("items") or [], 1):
        src = " | ".join(f"[{s.get('kind')} rank {s.get('rank')}] {str(s.get('text'))[:160]}" for s in it.get("sources") or [])
        lines.append(f"{k}. ({it.get('kind')}, {it.get('status')}) {it.get('decision')}\n   sources: {src}")
    return "\n".join(lines) or "(no specification)"


def generation_block(spec: dict, flags: list) -> str:
    """The block appended to the SQL-generation prompt (run.py --spec-from). All three strategies get the same one."""
    ans = (spec or {}).get("answer") or {}
    out = ["", "", "Specification of the question, written BEFORE any SQL by a reader who studied the question, the evidence "
           "and the data (items marked settled were decided by the quoted sentences; items marked open were not):",
           f"Answer: columns {ans.get('columns')}, rows {ans.get('rows')}, order {ans.get('order')}",
           item_text(spec)]
    if flags:
        out.append("Code checks still found these problems in the specification: " + "; ".join(map(str, flags)))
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
    a = ap.parse_args()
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
    llm = make_llm(a.model, thinking=thinking)
    lock, stop = threading.Lock(), threading.Event()

    def run(i):
        if stop.is_set():
            return
        try:
            rec = {"question_id": i, "db_id": Q[i]["db_id"], "checks": True, "thinking": thinking, **build(llm, Q[i])}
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
    print(f"done; input tokens {TOKENS['input']:,}, output {TOKENS['output']:,}")


def parse_ids(arg: str) -> list[int]:
    """'1,2,3' or '@path' (file with ids separated by commas or newlines)."""
    text = Path(arg[1:]).read_text(encoding="utf-8") if arg.startswith("@") else arg
    return [int(x) for x in re.split(r"[,\s]+", text.strip()) if x]


if __name__ == "__main__":
    main()
