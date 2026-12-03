"""Selection: "where do the candidates differ -> why -> what does the question say". No voting, no scoring.

For each question:
 1. Run the SQL of each strategy (in the order given, normally direct, grain, decompose) and group the candidates by
    result (same set of rows, as the BIRD scorer compares). One group: done, no model call.
 2. type_rule: two groups with the same values that differ only in value type, where one returns a stored column as
    stored and the other only CASTs that same column: the CAST group is dropped (stored values are returned as stored).
 3. Two or more groups left:
    a. the specification built before generation (spec.py, passed with --spec-from) is reused; no new model call;
    b. code finds where they differ: rows only in one group; edge-case checks (edge_checks.all_checks) on each group's
       SQL; outer-SELECT differences (WHERE conditions, DISTINCT, LIMIT, JOIN kind); same values in another column order
       or another type; result shape against the specification's answer (a fact only, never a reason to drop a group);
    c. code isolates causes with one-change variants: remove one condition / DISTINCT / LIMIT, or switch one JOIN kind,
       in one group and run it. If the result becomes exactly another group's result, that change explains the
       difference and becomes its own point; otherwise it is only listed as information;
    d. the decider (decide.py, thinking) sees every point at once, with the specification. For points no sentence
       settles it reads the question again and guesses, and gives an overall guess for the whole question;
    e. code checks each quoted sentence verbatim (decide.quote_exact); only points with a valid quote are DECIDED;
    f. groups that get a decided point wrong are eliminated. One left: chosen (how = decided). Several left: the
       decider's overall guess if still alive (open_guess), else the first by strategy order (open_order). If decided
       points eliminate every group, the conflict is recorded and the same guess rule runs on all groups
       (conflict_guess / conflict_order). Every guess is labelled as such.
Writes each question as soon as it is done (predictions.jsonl; traces.jsonl holds every model call); re-running
continues; an API error stops the run with exit code 1.

    python -m text2sql_agent.selection agent_direct_spec__deepseek-flash agent_grain_spec__deepseek-flash         agent_decompose_spec__deepseek-flash --spec-from runs/spec_dev__deepseek-flash --out runs/selection_dev__deepseek-flash
"""
import argparse
import collections
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sqlglot
from sqlglot import exp

from . import decide as decide_mod
from . import edge_checks as ec
from .common import DEFAULT_MODEL, RUNS_DIR, call_trace_start, call_trace_take, load_questions, make_llm
from .spec import item_text, load_specs, parse_ids
from .sql_tree import DIALECT, Scope, db_info, parse
MAX_DIFF_POINTS = 6


# ---------------------------------------------------------------- c. isolating causes
def _conjuncts(node):
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    if isinstance(node, exp.Paren) and isinstance(node.this, exp.And):
        return _conjuncts(node.this)
    return [node]


def _norm_conj(node, sc) -> str:
    """The condition rewritten with real table names instead of aliases, to compare across candidates."""
    c = node.copy()
    for col in c.find_all(exp.Column):
        r = sc.resolve(col)
        if r:
            col.set("table", exp.to_identifier(r[0]))
    return " ".join(c.sql(dialect=DIALECT).lower().split())


def features(sql: str, q: dict):
    """Parts of the outer SELECT: {"where": {normalised form: node}, "distinct", "limit", "joins"}; None if unreadable."""
    tree = parse(sql)
    if not isinstance(tree, exp.Select):
        return None
    sc = Scope(tree, db_info(q["db_id"]))
    where = tree.args.get("where")
    conj = {_norm_conj(c, sc): c for c in _conjuncts(where.this)} if where is not None else {}
    lim = tree.args.get("limit")
    joins = {}
    for j in tree.args.get("joins") or []:
        if isinstance(j.this, exp.Table):
            joins.setdefault(j.this.name.lower(), (j.args.get("side") or "INNER").upper())
    return {"where": conj, "distinct": bool(tree.args.get("distinct")), "limit": lim.sql(dialect=DIALECT) if lim else None,
            "joins": joins}


def _without_conj(sql: str, q: dict, key: str):
    tree = parse(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("where") is None:
        return None
    sc = Scope(tree, db_info(q["db_id"]))
    rest = [c for c in _conjuncts(tree.args["where"].this) if _norm_conj(c, sc) != key]
    if len(rest) == len(_conjuncts(tree.args["where"].this)):
        return None
    tree.set("where", None)
    for c in rest:
        tree.where(c.copy(), copy=False)
    return tree.sql(dialect=DIALECT)


def _toggle(sql: str, key: str):
    tree = parse(sql)
    if not isinstance(tree, exp.Select):
        return None
    tree.set(key, None)
    return tree.sql(dialect=DIALECT)


def _set_join(sql: str, table: str, side: str):
    """Switch the JOIN kind of the first join to `table` to side (INNER or LEFT)."""
    tree = parse(sql)
    if not isinstance(tree, exp.Select):
        return None
    for j in tree.args.get("joins") or []:
        if isinstance(j.this, exp.Table) and j.this.name.lower() == table:
            j.set("side", None if side == "INNER" else side)
            j.set("kind", None)
            return tree.sql(dialect=DIALECT)
    return None


def attribute(groups: list, q: dict):
    """Differences in the outer SELECT, each tested with a variant that changes only that place.
    Returns (isolated, not isolated):
      - isolated: removing it from candidate k gives EXACTLY another candidate's result, so the data proves it is the
        cause of the difference. Only these become separate points for the decider, with candidate k as "with" and the
        candidates having the variant's result as "without".
      - not isolated: removing it changes the result, but not into any candidate's result (for example two candidates
        write the same filter in two ways, or differ inside a subquery). Recorded as information only, NEVER a point
        that eliminates groups (an earlier version did, and eliminated correct groups)."""
    feats = [features(g["sql"], q) for g in groups]
    done, open_, seen = [], [], set()
    for k, f in enumerate(feats):
        if f is None:
            continue
        others = [x for j, x in enumerate(feats) if j != k and x is not None]
        diffs = []
        for key in f["where"]:
            if any(key not in o["where"] for o in others):
                diffs.append(("where", key, f"the condition {f['where'][key].sql(dialect=DIALECT)}",
                              _without_conj(groups[k]["sql"], q, key)))
        if f["distinct"] and any(not o["distinct"] for o in others):
            diffs.append(("distinct", "distinct", "SELECT DISTINCT", _toggle(groups[k]["sql"], "distinct")))
        if f["limit"] and any(o["limit"] != f["limit"] for o in others):
            diffs.append(("limit", f["limit"], f["limit"], _toggle(groups[k]["sql"], "limit")))
        for t, side in f["joins"].items():
            for o in others:
                if t in o["joins"] and o["joins"][t] != side:
                    diffs.append(("join", f"{t}:{side}", f"{side} JOIN {t} (instead of {o['joins'][t]} JOIN)",
                                  _set_join(groups[k]["sql"], t, o["joins"][t])))
                    break
        for kind, key, label, variant in diffs:
            sk = ("join", key.split(":")[0]) if kind == "join" else (k, kind, key)   # JOIN: one point per table, no symmetric duplicate
            if sk in seen:
                continue
            res = ec.run(q["db_id"], variant) if variant else None
            if res is None or ec.same(res, groups[k]["res"]):
                continue                    # does not run, or the result does not change: not a cause
            hit = [j for j, g in enumerate(groups) if j != k and ec.same(res, g["res"])]
            rec = {"what": label, "candidate": k + 1, "variant_sql": variant}
            if hit or kind != "join":
                seen.add(sk)
            if hit:
                done.append({**rec, "groups_with": [k], "groups_without": hit})
            else:
                open_.append(rec)
    return done[:MAX_DIFF_POINTS], open_


# ---------------------------------------------------------------- building the points for the decider
def _only_rows(groups, k, n=5):
    others = set().union(*(set(g["res"][1]) for j, g in enumerate(groups) if j != k)) if len(groups) > 1 else set()
    only = [r for r in groups[k]["res"][1] if r not in others]
    return only[:n], len(only)


def _norm_val(v):
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 9)
    return v


def shape_facts(groups: list) -> list:
    """Facts code can prove for each pair of groups: same values in another column order, or only another value type
    (e.g. '2015' versus 2015). So the decider looks at the real difference."""
    import itertools
    out = []
    for i, j in itertools.combinations(range(len(groups)), 2):
        (ci, ri), (cj, rj) = groups[i]["res"], groups[j]["res"]
        if len(ci) == len(cj) and len(ri) == len(rj):
            ni = {tuple(_norm_val(v) for v in r) for r in ri}
            nj = {tuple(_norm_val(v) for v in r) for r in rj}
            if ni == nj:
                out.append(f"Candidates {i + 1} and {j + 1} return the same values; they differ only in the type of the values "
                           "(for example text '2015' versus number 2015).")
                continue
            for perm in itertools.permutations(range(len(cj))):
                if list(perm) != list(range(len(cj))) and {tuple(r[k] for k in perm) for r in rj} == set(ri):
                    out.append(f"Candidates {i + 1} and {j + 1} return the same values; they differ only in the order of the "
                               f"columns: candidate {i + 1} returns {ci}, candidate {j + 1} returns {cj}.")
                    break
    return out


def _db_schema(db_id: str) -> dict:
    import sqlite3
    from .common import db_path
    con = sqlite3.connect(db_path(db_id))
    try:
        return {t: {r[1]: (r[2] or "TEXT") for r in con.execute(f'PRAGMA table_info("{t}")')}
                for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def _source_form(sql: str, k: int, schema: dict):
    """Trace output column k (through CTEs and subqueries) back to its source column with sqlglot.lineage.
    Returns ("stored", source) if every step is only a column name/alias; ("cast", source) if exactly one step is a CAST
    directly on the column and the others are column names; None otherwise (computation, function, not traceable).
    source = (table, column) in lower case."""
    from sqlglot.lineage import lineage
    try:
        tree = sqlglot.parse_one(sql, read=DIALECT)
        node = lineage(tree.selects[k].alias_or_name, sql, schema=schema, dialect=DIALECT)
    except Exception:  # noqa: BLE001
        return None
    casts, table, col = 0, None, None
    for n in node.walk():
        e = n.expression
        if isinstance(e, exp.Table):
            table = e.name.lower()
            continue
        e = e.this if isinstance(e, exp.Alias) else e
        if isinstance(e, exp.Cast) and isinstance(e.this, exp.Column):
            casts += 1
            col = e.this.name.lower()
        elif isinstance(e, exp.Column):
            col = e.name.lower()
        else:
            return None
    if table is None or col is None or casts > 1:
        return None
    return ("cast" if casts else "stored"), (table, col)


def type_rule(groups: list, q: dict) -> list:
    """The rule "a stored value is returned as stored", applied by CODE.
    Two groups return the same values and differ only in the type of some columns (e.g. '2015' versus 2015): if in
    EVERY such column one group returns the stored column itself and the other only CASTs that same column, the CAST
    group is dropped. When the source cannot be traced, or both sides compute/CAST, the rule does not apply and the
    decider judges as usual. Returns [{"drop", "keep", "columns", "source"}]."""
    import itertools
    out, schema = [], None
    for i, j in itertools.combinations(range(len(groups)), 2):
        (ci, ri), (cj, rj) = groups[i]["res"], groups[j]["res"]
        if len(ci) != len(cj) or len(ri) != len(rj) or not ri:
            continue
        if {tuple(_norm_val(v) for v in r) for r in ri} != {tuple(_norm_val(v) for v in r) for r in rj}:
            continue
        diff = [k for k in range(len(ci)) if {type(r[k]).__name__ for r in ri} != {type(r[k]).__name__ for r in rj}]
        if not diff:
            continue
        schema = schema or _db_schema(q["db_id"])
        fi = [_source_form(groups[i]["sql"], k, schema) for k in diff]
        fj = [_source_form(groups[j]["sql"], k, schema) for k in diff]
        if None in fi or None in fj or any(a[1] != b[1] for a, b in zip(fi, fj)):
            continue
        for keep, drop, fk, fd in ((i, j, fi, fj), (j, i, fj, fi)):
            if all(a[0] == "stored" for a in fk) and all(b[0] == "cast" for b in fd):
                out.append({"drop": drop, "keep": keep, "columns": [ci[k] for k in diff],
                            "source": [".".join(a[1]) for a in fk]})
    return out


def spec_shape_note(spec, res) -> str:
    """Compare the result shape with the specification's "answer" (number of columns; one row or many).
    Only a fact for the decider, NEVER a reason to drop a group: the "answer" part carries no quoted sentence, so it is
    not a decided requirement (the output items with quotes are among the specification's items)."""
    ans = (spec or {}).get("answer") or {}
    cols, rows = ans.get("columns"), str(ans.get("rows") or "").lower()
    if not isinstance(cols, list) or not cols:
        return ""
    n_cols, n_rows = len(res[0]), len(res[1])
    bits = [f"{n_cols} columns where the specification lists {len(cols)}" if n_cols != len(cols) else
            f"the {len(cols)} columns the specification lists"]
    if rows == "one":
        bits.append("one row as the specification says" if n_rows == 1 else f"{n_rows} rows where the specification says one")
    return "compared with the specification: " + ", ".join(bits)


def build_points(groups: list, q: dict, facts: dict, diffs: list, unexplained=(), spec=None) -> list:
    """Each point: kind, what, facts, options [{label, text, sql, result, note}], and "groups": {label: [group indexes]}."""
    pts = []
    opts, gmap = [], {}
    for k, g in enumerate(groups):
        only, n_only = _only_rows(groups, k)
        notes = [f"{len(g['res'][1])} rows, {len(g['res'][0])} columns"]
        sn = spec_shape_note(spec, g["res"])
        if sn:
            notes.append(sn)
        if n_only:
            notes.append(f"{n_only} rows only in this candidate, e.g. {only}")
        notes += [f"[{f['kind']}] {f['fact']}" for f in facts[k] if not f.get("alt_sql")]   # facts without an alternative reading
        opts.append({"label": str(k + 1), "text": f"candidate {k + 1}", "sql": g["sql"], "result": ec.show(g["res"]),
                     "note": "; ".join(notes)})
        gmap[str(k + 1)] = [k]
    pts.append({"kind": "whole answer", "what": "which candidate returns what the question asks", "facts": "",
                "options": opts, "groups": gmap})
    shape = shape_facts(groups)
    if shape:
        pts[0]["facts"] = " ".join(shape)
    if unexplained:
        pts[0]["facts"] = (pts[0]["facts"] + " " if pts[0]["facts"] else "") + ("Other differences that code could not tie to one candidate's result (removing them changes the "
                           "result, but not into another candidate's result): "
                           + "; ".join(f"{d['what']} in candidate {d['candidate']}" for d in unexplained[:6]))
    for d in diffs:
        pts.append({"kind": "difference", "what": f"{d['what']}: in candidate {d['candidate']}",
                    "facts": f"Removing it from candidate {d['candidate']} gives exactly the result of candidate(s) "
                             f"{[j + 1 for j in d['groups_without']]}, so this is what makes them differ.",
                    "options": [{"label": "A", "text": f"with {d['what']}"}, {"label": "B", "text": f"without {d['what']}"}],
                    "groups": {"A": d["groups_with"], "B": d["groups_without"]}})
    for k, fs in facts.items():
        for f in fs:
            if not f.get("alt_sql"):
                continue
            same_as = [j for j, g in enumerate(groups) if j != k and ec.same(f["alt"], g["res"])]
            pts.append({"kind": f["kind"], "what": f"candidate {k + 1}: {f['where']}", "facts": f["fact"],
                        "options": [{"label": "A", "text": f"{f['base_label']} (candidate {k + 1} as written)",
                                     "result": ec.show(f["base"])},
                                    {"label": "B", "text": f["alt_label"]
                                     + (f" (same result as candidate {same_as[0] + 1})" if same_as else ""),
                                     "sql": f["alt_sql"], "result": ec.show(f["alt"])}],
                        "groups": {"A": [k], "B": same_as}})
    return pts


def eliminate(points: list, answers: list, n: int):
    """Returns (groups alive, groups eliminated per point, conflict or not). The order of the points does not matter."""
    out = []
    for p, a in zip(points, answers):
        if a["status"] != "decided":
            out.append(set())
            continue
        involved = set().union(*p["groups"].values())
        right = set().union(*(p["groups"].get(x, []) for x in a["right"]))
        out.append(involved - right)
    alive = set(range(n)) - set().union(*out) if out else set(range(n))
    return alive, out, not alive


# ---------------------------------------------------------------- run
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders inside runs/, in strategy order (used when a guess falls back to order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", help="question_ids: '1,2,3' or @file")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spec-from", required=True,
                    help="folder with specs.jsonl (spec.py): the specification built before generation is reused")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fake-decider", choices=["open", "A", "bad"],
                    help="NO API CALLS: a fixed decider, to test the code paths")
    a = ap.parse_args()

    Q = {q["question_id"]: q for q in load_questions()}
    preds = {r: {json.loads(l)["question_id"]: json.loads(l)["sql"]
                 for l in (RUNS_DIR / r / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
             for r in a.runs}
    ids = sorted(set.intersection(*(set(p) for p in preds.values())))     # only questions every run has
    if a.ids:
        want = set(parse_ids(a.ids))
        ids = [i for i in ids if i in want]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {i: {"spec": r.get("spec"), "flags": r.get("flags") or []} for i, r in load_specs(a.spec_from).items()}
    missing = [i for i in ids if i not in specs]
    if missing:
        raise SystemExit(f"--spec-from: no specification for questions {missing}")
    if a.fake_decider:
        from .replay import FixedDecider
        llm_decide = FixedDecider(answer=a.fake_decider)
    else:
        llm_decide = make_llm(a.model, thinking=True)

    def solve(i):
        q = Q[i]
        groups = []
        for r in a.runs:
            sql = preds[r].get(i) or ""
            res = ec.run(q["db_id"], sql) if sql else None
            if res is None:
                continue
            g = next((g for g in groups if ec.same(g["res"], res)), None)
            if g:
                g["runs"].append(r)
            else:
                groups.append({"sql": sql, "res": res, "runs": [r]})
        rec = {"question_id": i, "db_id": q["db_id"], "difficulty": q["difficulty"], "n_groups": len(groups),
               "group_runs": [g["runs"] for g in groups], "group_sqls": [g["sql"] for g in groups], "model_calls": 0}
        if not groups:
            return {**rec, "sql": preds[a.runs[0]].get(i), "how": "no_valid_candidate"}
        if len(groups) == 1:
            return {**rec, "sql": groups[0]["sql"], "how": "single_group"}
        tr = type_rule(groups, q)
        if tr:
            dropped = {t["drop"] for t in tr}
            rec["type_rule"] = [{**t, "drop_runs": groups[t["drop"]]["runs"], "keep_runs": groups[t["keep"]]["runs"]} for t in tr]
            groups = [g for k, g in enumerate(groups) if k not in dropped]
            if len(groups) == 1:
                return {**rec, "sql": groups[0]["sql"], "how": "type_rule"}
        spec = specs[i]                        # the specification of the generation step; no model call
        rec["spec_source"] = a.spec_from
        rec["spec"], rec["spec_flags"] = spec["spec"], spec["flags"]
        facts = {k: [f for f in ec.all_checks(g["sql"], q) if "error" not in f] for k, g in enumerate(groups)}
        diffs, unexplained = attribute(groups, q)
        points = build_points(groups, q, facts, diffs, unexplained, spec["spec"])
        ctx = ""
        if spec["spec"]:
            ans = (spec["spec"].get("answer") or {})
            ctx = ("A specification of how the question must be read was written BEFORE any candidate was seen "
                   "(it may be wrong; decide from the question and evidence):\n"
                   f"Answer: columns {ans.get('columns')}, rows {ans.get('rows')}, order {ans.get('order')}\n"
                   + item_text(spec["spec"]))
        ans = decide_mod.decide(llm_decide, q, points, context=ctx, want_guess=True)
        rec["model_calls"] += 1
        alive, elim, conflict = eliminate(points, ans["points"], len(groups))
        rec.update({"facts": {str(k + 1): [{x: v for x, v in f.items() if x not in ("base", "alt")} for f in fs]
                              for k, fs in facts.items()},
                    "diffs": diffs, "unexplained": unexplained, "points": [{x: v for x, v in p.items() if x != "options"}
                                               | {"options": [o["label"] + ": " + o["text"] for o in p["options"]]}
                                               for p in points],
                    "answers": ans["points"], "overall_guess": ans["overall_guess"], "eliminated": [sorted(e) for e in elim],
                    "alive": sorted(alive), "decide_usage": ans["usage"], "reasoning_chars": ans["reasoning_chars"], "prompt_chars": ans["prompt_chars"],
                    "decide_raw": ans["raw"]})
        pool = sorted(alive) if not conflict else list(range(len(groups)))
        prefix = "conflict_" if conflict else ""
        if len(pool) == 1:
            return {**rec, "sql": groups[pool[0]]["sql"], "how": "decided"}
        guess = int(ans["overall_guess"]) - 1 if (ans["overall_guess"] or "").isdigit() else None
        if guess in pool:
            return {**rec, "sql": groups[guess]["sql"], "how": prefix + "open_guess"}
        return {**rec, "sql": groups[pool[0]]["sql"], "how": prefix + "open_order"}

    pred_file = out_dir / "predictions.jsonl"
    done = {}
    if pred_file.exists():
        for l in pred_file.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["question_id"]] = r
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} questions, {len(done)} done, {len(todo)} to go", flush=True)
    lock, stop = threading.Lock(), threading.Event()

    def run_one(i):
        if stop.is_set():
            return
        call_trace_start()
        try:
            r = solve(i)
        except Exception as e:  # noqa: BLE001
            call_trace_take()
            stop.set()
            print(f"ERROR at question {i}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            return
        calls = call_trace_take()
        with lock:
            done[i] = r
            with open(pred_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            with open(out_dir / "traces.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"question_id": i, "calls": calls}, ensure_ascii=False, default=str) + "\n")
            n = sum(1 for j in ids if j in done)
            if n % 10 == 0 or n == len(ids):
                print(f"  progress {n}/{len(ids)}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run_one, todo))
    if stop.is_set() or any(i not in done for i in ids):
        print(f"Stopped on an error: {sum(1 for i in ids if i in done)}/{len(ids)} questions done. "
              "On an API error (402...), top up and run the same command again to continue.", flush=True)
        sys.exit(1)
    recs = [done[i] for i in ids]
    with open(pred_file, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"{len(recs)} questions, {time.time() - t0:.0f}s, {sum(r['model_calls'] for r in recs)} model calls, "
          f"{dict(collections.Counter(r['how'] for r in recs))}")


if __name__ == "__main__":
    main()
