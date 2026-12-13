"""SQL generation agent (LangGraph), one strategy per graph.

START -> prepare_prompt -> agent <-> tools -> check_final_sql -> (problem: back to agent) -> submit -> END

- prepare_prompt: the official BIRD prompt with the rich schema plus the semantic layer's data facts, extra
  instructions, the strategy's text, the reading rules, SQL facts and (optionally) the specification block.
- agent: DeepSeek without thinking, with one tool, run_sql (at most MAX_TOOL_CALLS calls).
- check_final_sql: runs the final SQL and asks back, in one message, about every kind of problem not asked before:
  SQL error / no SQL block; 0 rows or an all-NULL first row; no Reading section; a filter value absent from the data;
  a negative condition on an INNER JOIN with NULL keys; join fan-out and all-NULL output columns (these two only when
  the decider, with thinking, says the question asks for it and quotes the sentence). At most MAX_REVISIONS rounds.
- At the end, settle() runs the code-proven readings: stored copies (recompute unless the decider quotes a sentence
  asking for the stored value), values contained in other values, half-handled NULL/blank values; then pad_codes.
"""
import json
import re
import time
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph

from . import decide as decide_mod
from . import edge_checks
from . import final_checks
from .common import (
    FINAL_TIMEOUT_S, MAX_REVISIONS, MAX_TOOL_CALLS, RICH_SCHEMA_DIR, TOOL_TIMEOUT_S,
    cached_input_tokens, execute, extract_sql, fill_template, format_result, invoke_with_retry, message_text,
    official_question_block,
)
from .reading_rules import DATA_RULES, DATA_RULES_GIVEN, RANKS, RANKS_GIVEN, WORDS, WORDS_GIVEN

STRATEGIES = ("direct", "grain", "decompose")

# Added at the end of the "Instructions:" section of the official prompt; the rest of that prompt is unchanged.
EXTRA_INSTRUCTIONS = f"""
- The evidence (if any, the line before the question) explains meanings and formulas. It is not SQL syntax: rewrite it in valid SQLite (for example, SQLite has no DIVIDE function).
- You can call the tool `run_sql` to run read-only SQL on this database. Before filtering on a text value, check how it is really stored (exact spelling, case, format) with queries like SELECT DISTINCT col FROM t or WHERE col LIKE '%...%'. You may also test parts of your query. You have at most {MAX_TOOL_CALLS} tool calls.
- When you are done, reply with the final SQL in a ```sql code block and do not call any tool in that reply."""

OUTPUT_COLUMNS_RULE = """- Output columns: return exactly the values the question asks for, one column per requested value, in the order asked. Add no extra columns (no helper counts, ids, or values used only for sorting or filtering) and leave none out. If the question asks "how many", return the count, not the list."""

# The part of each strategy that comes before the reading rules. Plain wording, no BIRD table or question.
STRATEGY_TEXT = {
    "direct": "",
    "grain": """
- In your Reading section (see "How to read the question" below), also add one line "Grain:": what one row of the answer represents; what is counted, summed or averaged and at which grain (e.g. books, single copies, distinct authors); which columns hold it; and whether one stored row or cell is exactly one such unit (a cell may hold a list of several items, a table may repeat the same entity).""",
    "decompose": """
- After the Reading section (see "How to read the question" below), write a short "Sub-questions:" section: break the question into the smaller questions it depends on (e.g. which rows qualify, what is computed for them, how results are combined), each with a short SQL draft. Use run_sql to check the sub-queries you are unsure about, then combine them into one final query and check that its result agrees with the sub-results.
""" + OUTPUT_COLUMNS_RULE,
}

READING_RULES = """

How to read the question (do this first, before writing any SQL):
Start your first reply with a "Reading:" section. In it, for each idea that two or more sources speak about (a sentence of the question, a sentence of the evidence, a column of the schema), quote the sentences whole in double quotes, give each source a rank, and follow the strongest one.
""" + RANKS + "\n" + DATA_RULES + "\n" + WORDS + """
If no idea has two or more sources and no data fact applies, write "Reading: nothing to settle"."""

# --follow-given (spec.py, 2026-12-09, user decision): quote the sentences whole, no rank on each source; follow what
# is given as written; ranks only when two sources contradict. RANKS_GIVEN, DATA_RULES_GIVEN, WORDS_GIVEN: a schema
# description stands with the question and the evidence. Used when q["_follow_given"] (set by run.py from the
# specification record); the decider (decide.PROMPT_GIVEN), settle() / fanout / null_output (_acts) and the ask-back
# messages (final_checks._given) follow the same rules.
_RANK_EACH = ", give each source a rank, and follow the strongest one."
assert READING_RULES.count(_RANK_EACH) == 1 and READING_RULES.count(RANKS) == 1 and READING_RULES.count(DATA_RULES) == 1 \
    and READING_RULES.count(WORDS) == 1
READING_RULES_GIVEN = READING_RULES.replace(
    _RANK_EACH, ". Follow what the question, the evidence and the schema descriptions say, as written. Only when two "
                "of them contradict each other, rank them (below) and follow the stronger one, and say which one you "
                "follow and why.").replace(RANKS, RANKS_GIVEN).replace(DATA_RULES, DATA_RULES_GIVEN).replace(WORDS, WORDS_GIVEN)

# Facts about SQL only; what to count or keep is decided by the question, not by a rule here.
SQL_FACTS = """

Facts about SQL to keep in mind before your final answer:
- Joining a one-to-many table repeats the rows of the other table once per match.
- ORDER BY ... ASC puts NULLs first; MIN, MAX, AVG, SUM and COUNT(column) ignore NULLs.
- Do not add filters the question does not ask for."""


# ---------- Semantic layer (data_facts.py, built once from the databases) ----------
_semantic = {}


def annotate_semantic(schema: str, db_id: str, file_name: str = "semantic_layer.json") -> str:
    """Append '; data facts: ...' to the schema lines of columns that have notes in schemas/<file_name>."""
    if file_name not in _semantic:
        _semantic[file_name] = json.loads((RICH_SCHEMA_DIR / file_name).read_text(encoding="utf-8"))
    tags = _semantic[file_name].get(db_id, {})
    if not tags:
        return schema
    out, table = [], None
    for line in schema.split("\n"):
        m = re.match(r"CREATE TABLE `(.+)` \(", line)
        if m:
            table = m.group(1)
        m = re.match(r"    `(.+?)` ", line)
        if m and f"{table}.{m.group(1)}" in tags:
            line += "; data facts: " + "; ".join(tags[f"{table}.{m.group(1)}"])
        out.append(line)
    return "\n".join(out)


def build_prompt(q: dict, strategy: str) -> str:
    """prepare_prompt: q may carry "_spec_block" (spec.generation_block), appended after the SQL facts."""
    schema = (RICH_SCHEMA_DIR / f"{q['db_id']}.txt").read_text(encoding="utf-8")
    schema = annotate_semantic(schema, q["db_id"])
    prompt = fill_template(schema, official_question_block(q))
    extra = (EXTRA_INSTRUCTIONS + STRATEGY_TEXT[strategy]
             + (READING_RULES_GIVEN if q.get("_follow_given") else READING_RULES) + SQL_FACTS)
    if q.get("_spec_block"):
        extra += q["_spec_block"]
    return prompt.replace("\n\nOutput Format:", extra + "\n\nOutput Format:", 1)


# ---------- Generation-time checks that ask the decider ----------
def _decide_event(kind, sql, text, a, ans):
    return {"type": kind, "sql_in": sql, "facts": text, "answer": [a], "usage": ans["usage"],
            "reasoning_chars": ans["reasoning_chars"], "reasoning": ans["reasoning"], "raw": ans["raw"]}


def _acts(a: dict, q: dict) -> bool:
    """A decider answer the code acts on: a verified quote, or with --follow-given also the specification item it
    follows (decide._given_answer). guess / open / bad_* leave the default."""
    return a["status"] == "decided" or (bool(q.get("_follow_given")) and a["status"] == "item")


def _basis(a: dict, q: dict) -> str:
    """What the agent is told the reading rests on: the quoted sentence (flag off: unchanged wording), or with
    --follow-given the quote or the specification item."""
    if q.get("_follow_given") and a["status"] == "item":
        return f'specification item {a["item"]}: {a["item_text"]}'
    return '"' + a.get("sentence_full", a["sentence"]) + '"'


def _item_of(a) -> dict:
    """Recorded with a decision when the decider followed a specification item (--follow-given only)."""
    return {"item": a["item"]} if a and a.get("status") == "item" else {}


def fanout_check(sql: str, q: dict, decide_llm):
    """Join fan-out under an aggregate. Not found: (None, None). Found: the decider reads the question; if it decides
    that each row of the repeated table must be used once (B) and quotes the sentence, the agent is asked to rewrite.
    Returns (message for the agent or None, trace event)."""
    facts = edge_checks.check_join_fanout(sql, q)
    if not facts:
        return None, None
    text = " ".join(f["fact"] for f in facts)
    point = {"kind": "join_fanout", "what": "rows repeated by the joins", "facts": text,
             "options": [{"label": "A", "text": "keep the computation over the joined rows as they are (what the question "
                                                "counts, sums or averages is each joined row)",
                          "sql": sql, "result": edge_checks.show(facts[0]["base"])},
                         {"label": "B", "text": "use each row of the repeated table only once (the repetition comes from "
                                                "the joins, not from what the question asks)"}]}
    ans = decide_mod.decide(decide_llm, q, [point])
    a = ans["points"][0]
    ev = _decide_event("decide_fanout", sql, text, a, ans)
    if _acts(a, q) and a["right"] == ["B"]:
        return ("Fact from the data: " + text + (" What is given" if q.get("_follow_given") else " The question")
                + " asks for each such row to be used once (" + _basis(a, q) + "). Rewrite the final SQL so that no row "
                "of that table is counted, summed or averaged more than once, then reply with the final SQL in a ```sql "
                "code block."), ev
    return None, ev


def null_output_check(sql: str, q: dict, decide_llm):
    """Output columns that are NULL in every result row; same flow as fanout_check."""
    facts = edge_checks.check_null_output(sql, q)
    if not facts:
        return None, None
    text = " ".join(f["fact"] for f in facts)
    point = {"kind": "null_output", "what": "output columns that are NULL in every result row", "facts": text,
             "options": [{"label": "A", "text": "keep it: for these rows the value the question asks for is really not "
                                                "recorded anywhere", "sql": sql, "result": edge_checks.show(facts[0]["base"])},
                         {"label": "B", "text": "the value the question asks for is recorded in another column or table; "
                                                "the SQL reads it from the wrong place"}]}
    ans = decide_mod.decide(decide_llm, q, [point])
    a = ans["points"][0]
    ev = _decide_event("decide_null_output", sql, text, a, ans)
    if _acts(a, q) and a["right"] == ["B"]:
        return ("Fact from the data: " + text + (" What is given" if q.get("_follow_given") else " The question")
                + " asks for this value (" + _basis(a, q) + "). Use run_sql to find the column or table where it is "
                "recorded for these rows, rewrite the final SQL to read it from there, then reply with the final SQL in a "
                "```sql code block."), ev
    return None, ev


# ---------- End of generation: code runs both readings, the decider settles only real differences ----------
def _partial_missing_facts(sql: str, q: dict) -> list:
    """The "NULL handled but blank not (or the reverse)" part of the blank-values check."""
    return [f for f in edge_checks.check_blank_values(sql, q) if f["where"].endswith("(NULL and blank)")]


def settle(sql: str, q: dict, decide_llm, null_checks: bool = True):
    """Returns (final sql, [rules applied], decisions, trace event).
    --follow-given: a decider answer that follows a specification item (status "item"), or quotes a schema description,
    acts like a quoted sentence; "guess" keeps the default below.
    - Stored copy: recomputed from its parts by default; kept as stored only if the decider picks the stored value and
      quotes a sentence of the question/evidence that asks for it. Per column.
    - Value contained in other values: kept as written by default; widened only if the decider picks the wider reading
      with a quoted sentence.
    - Half-handled NULL/blank values (null_checks): treated as "no value" both ways only on a decided, quoted B.
    Every check only fires when the two readings give different results. pad_codes runs last."""
    facts = edge_checks.check_stored_copy(sql, q) + edge_checks.check_contained(sql, q)
    if null_checks:
        facts += _partial_missing_facts(sql, q)
    event = {"type": "decide", "sql_in": sql, "facts": [{k: v for k, v in f.items() if k not in ("base", "alt")} for f in facts]}
    answer = None
    if facts:
        points = [{"kind": f["kind"], "what": f["where"], "facts": f["fact"],
                   "options": [{"label": "A", "text": f["base_label"], "sql": sql, "result": edge_checks.show(f["base"])},
                               {"label": "B", "text": f["alt_label"], "sql": f["alt_sql"], "result": edge_checks.show(f["alt"])}]}
                  for f in facts]
        answer = decide_mod.decide(decide_llm, q, points)
        event.update({"answer": answer["points"], "usage": answer["usage"], "reasoning_chars": answer["reasoning_chars"],
                      "reasoning": answer["reasoning"], "raw": answer["raw"]})
    decided = {id(f): (answer["points"][k] if answer else None) for k, f in enumerate(facts)}
    keep, decisions, out, broadened = set(), [], sql, []
    for f in facts:
        a = decided[id(f)]
        status = a["status"] if a else "not_asked"
        if f["kind"] == "stored_copy":
            stored = bool(a) and _acts(a, q) and a["right"] == ["A"]
            if stored:
                keep.add(f["params"]["column"])
            decisions.append({"kind": "stored_copy", "column": f["params"]["column"],
                              "choice": "as stored" if stored else "computed", "status": status,
                              "quote": a.get("sentence") if a else None, **_item_of(a)})
        elif f["kind"] == "blank_values":
            # Decided B (NULL and blank both mean "no value"): rebuild the alternative on the current SQL (it may have
            # been widened above) and apply it.
            both = bool(a) and _acts(a, q) and a["right"] == ["B"]
            if both:
                again = [g for g in _partial_missing_facts(out, q) if g["where"] == f["where"]]
                if again and again[0]["alt_sql"] and edge_checks.run(q["db_id"], again[0]["alt_sql"]) is not None:
                    out = again[0]["alt_sql"]
                    broadened.append(f["where"])
            decisions.append({"kind": "blank_values", "column": f["where"],
                              "choice": "NULL and blank are both no value" if both else "as written",
                              "status": status, "quote": a.get("sentence") if a else None, **_item_of(a)})
        else:
            wide = bool(a) and _acts(a, q) and a["right"] == ["B"]
            if wide:
                p = f["params"]
                new = edge_checks.broaden_sql(out, q, p["table"], p["column"], p["value"], p["extra"])
                if new and edge_checks.run(q["db_id"], new) is not None:
                    out = new
                    broadened.append(f'{p["table"]}.{p["column"]}={p["value"]!r}')
            decisions.append({"kind": "contained", "column": f["params"]["table"] + "." + f["params"]["column"],
                              "value": f["params"]["value"], "choice": "other values count" if wide else "as written",
                              "status": status, "quote": a.get("sentence") if a else None, **_item_of(a)})
    done = ["broaden"] if broadened else []
    _all, touched = edge_checks.recompute_sql(out, q)
    only = set(touched) - keep
    if only:
        new, _ = edge_checks.recompute_sql(out, q, only=only)
        if new and edge_checks.run(q["db_id"], new) is not None:
            out, done = new, done + ["recompute"]
    out2, pad = final_checks.apply_pad_codes(out, q)
    if edge_checks.run(q["db_id"], out2) is None:
        out2, pad = out, []
    event.update({"sql_out": out2, "kept_stored": sorted(keep)})
    return out2, done + pad, decisions, event


# ---------- The only tool ----------
@tool
def run_sql(query: str) -> str:
    """Run a read-only SQLite query on the current database and return at most 20 rows.
    Use it to look at real stored values before filtering, or to test part of a query."""
    raise RuntimeError("Executed inside the tools node; never called directly.")


# ---------- State ----------
class State(MessagesState):
    question: dict                 # one line of mini_dev_sqlite.jsonl (the gold SQL field is never used)
    tool_calls_used: int
    revisions: int
    last_checked_sql: Optional[str]
    final_sql: Optional[str]
    asked: list                    # kinds of question already asked back (each at most once)
    enforced: list                 # rewrites code applied to the final SQL
    decisions: list                # what the decider settled at the end (stored copies, contained values, blanks)
    events: list                   # trace only: every model call, every check, the final step; never changes behaviour


def make_graph(llm, strategy: str, decide_llm, fanout: bool = True, null_checks: bool = True):
    """llm: generation model (no thinking). decide_llm: the decider (thinking). fanout / null_checks: generation-time
    checks, on by default (switch off only for ablations)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    llm_with_tools = llm.bind_tools([run_sql])

    def prepare_prompt(state: State):
        return {"messages": [HumanMessage(build_prompt(state["question"], strategy))],
                "tool_calls_used": 0, "revisions": 0, "last_checked_sql": None, "final_sql": None,
                "asked": [], "enforced": [], "decisions": [], "events": []}

    def _llm_event(reply, t0, forced_final):
        u = reply.usage_metadata or {}
        return {"type": "llm", "seconds": round(time.time() - t0, 2), "input_tokens": u.get("input_tokens", 0),
                "cached_input_tokens": cached_input_tokens(reply), "output_tokens": u.get("output_tokens", 0),
                "reasoning_chars": len((reply.additional_kwargs or {}).get("reasoning_content") or ""),
                "tool_calls": len(reply.tool_calls or []), "forced_final": forced_final}

    def agent(state: State):
        events = list(state.get("events") or [])
        t0 = time.time()
        if state["tool_calls_used"] >= MAX_TOOL_CALLS:
            # Out of tool calls: no tools offered, the final SQL is required now.
            note = HumanMessage("You have used all tool calls. Write the final SQL now in a ```sql code block.")
            reply = invoke_with_retry(llm, state["messages"] + [note])
            return {"messages": [note, reply], "events": events + [_llm_event(reply, t0, True)]}
        reply = invoke_with_retry(llm_with_tools, state["messages"])
        return {"messages": [reply], "events": events + [_llm_event(reply, t0, False)]}

    def route_after_agent(state: State):
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "check_final_sql"

    # tools: at most 20 rows, 100 characters per cell, 10-second timeout
    def tools(state: State):
        db_id = state["question"]["db_id"]
        out = []
        for tc in state["messages"][-1].tool_calls:
            args = tc.get("args") or {}
            if tc["name"] != "run_sql":
                text = f"ERROR: unknown tool {tc['name']}"
            elif isinstance(args.get("query"), str) and args["query"].strip():
                text = format_result(*execute(db_id, args["query"], TOOL_TIMEOUT_S, max_rows=20))
            elif isinstance(args.get("queries"), list) and args["queries"]:
                # The model sometimes sends a list: run each, at most 3.
                parts = [f"Query {k}: {s}\n" + format_result(*execute(db_id, str(s), TOOL_TIMEOUT_S, max_rows=20))
                         for k, s in enumerate(args["queries"][:3], 1)]
                text = "\n\n".join(parts) + "\n(Note: run_sql takes one argument `query`, a single SQL string.)"
            else:
                text = "ERROR: run_sql takes one argument `query` (a single SQL string)."
            out.append(ToolMessage(content=text, tool_call_id=tc["id"]))
        return {"messages": out, "tool_calls_used": state["tool_calls_used"] + len(out)}

    def check_final_sql(state: State):
        sql = extract_sql(message_text(state["messages"][-1].content))
        problem = None
        if sql is None:
            problem = "I could not find a ```sql code block in your reply. Reply with the final SQL in a ```sql code block."
        else:
            cols, rows, more, error = execute(state["question"]["db_id"], sql, FINAL_TIMEOUT_S, max_rows=1)
            if error:
                problem = f"Your final SQL failed with: {error}\nFix it and reply with the corrected SQL in a ```sql code block."
            elif sql != state["last_checked_sql"] and (not rows or all(v is None for v in rows[0])):
                # Empty, or a first row that is all NULL (e.g. AVG over nothing): suspicious but possibly right;
                # sending the same SQL again accepts it.
                what = "0 rows" if not rows else "a first row where every value is NULL"
                problem = (f"Your final SQL returned {what}. This often means a filter or join condition is wrong. "
                           "Check the filter values and join conditions against the real data (you may use run_sql). "
                           "If you are sure this result is correct, reply with the same SQL again.")
        best = sql or state["final_sql"]   # keep the latest SQL we have
        asked = list(state.get("asked") or [])
        fan_events = []
        decisions = []
        if sql and not problem:
            # Every kind found and not asked before goes into ONE message, numbered in this fixed order.
            q = state["question"]
            reading = final_checks.reading_text(state["messages"])
            found = [("reading", final_checks.reading_problem(reading, q)), ("absent", final_checks.absent_problem(sql, q)),
                     ("null", final_checks.null_problem(sql, q))]
            if fanout and "fanout" not in asked:
                p_fan, ev = fanout_check(sql, q, decide_llm)
                if ev:
                    fan_events.append(ev)
                    if not p_fan:
                        asked.append("fanout")      # the decider was asked once: do not ask again at later checks
                found.append(("fanout", p_fan))
            if null_checks and "null_output" not in asked:
                p_nul, ev = null_output_check(sql, q, decide_llm)
                if ev:
                    fan_events.append(ev)
                    if not p_nul:
                        asked.append("null_output")
                found.append(("null_output", p_nul))
            new = [(k, p) for k, p in found if p and k not in asked]
            if new:
                asked += [k for k, _ in new]
                problem = ("\n\n".join(f"{n}. {p}" for n, (_, p) in enumerate(new, 1))
                           + "\n\nThen reply with the final SQL in a ```sql code block (the same SQL if it is already right).")
        # trace only: what this check saw and asked; a problem left when no revision is left is recorded as ignored
        events = list(state.get("events") or []) + fan_events + [{
            "type": "check", "revision": state["revisions"], "sql": sql, "problem": problem,
            "kinds": [k for k in asked if k not in (state.get("asked") or [])], "decisions": decisions,
            "ignored_no_revisions_left": bool(problem) and state["revisions"] >= MAX_REVISIONS}]
        if problem and state["revisions"] < MAX_REVISIONS:
            return {"messages": [HumanMessage(problem)], "revisions": state["revisions"] + 1,
                    "last_checked_sql": sql, "final_sql": best, "asked": asked, "decisions": decisions,
                    "events": events}
        before = best
        enforced = []
        if best:
            best, enforced, decisions, dec_event = settle(best, state["question"], decide_llm, null_checks=null_checks)
            events.append(dec_event)
        events.append({"type": "enforce", "before": before, "after": best, "rules": enforced})
        return {"final_sql": best, "last_checked_sql": sql, "asked": asked, "enforced": enforced, "decisions": decisions,
                "events": events}

    def route_after_check(state: State):
        return "agent" if isinstance(state["messages"][-1], HumanMessage) else "submit"

    def submit(state: State):          # the final SQL is in state["final_sql"]; run.py writes it out
        return {}

    g = StateGraph(State)
    g.add_node("prepare_prompt", prepare_prompt)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("check_final_sql", check_final_sql)
    g.add_node("submit", submit)
    g.add_edge(START, "prepare_prompt")
    g.add_edge("prepare_prompt", "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "check_final_sql"])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("check_final_sql", route_after_check, ["agent", "submit"])
    g.add_edge("submit", END)
    return g.compile()


def solve(graph, q: dict) -> dict:
    state = graph.invoke({"question": q, "messages": []}, config={"recursion_limit": 60})
    return {"sql": state["final_sql"], "messages": state["messages"],
            "tool_calls_used": state["tool_calls_used"], "revisions": state["revisions"],
            "asked": state.get("asked") or [], "enforced": state.get("enforced") or [],
            "decisions": state.get("decisions") or [], "events": state.get("events") or []}
