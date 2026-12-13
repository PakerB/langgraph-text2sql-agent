"""Checks on the agent's final SQL (graph node check_final_sql) and the one rewrite code applies by itself.

Asked back to the agent (each kind at most once; the agent may keep its SQL):
  - reading_problem: the replies have no "Reading:" section.
  - absent_problem:  a text literal compared with = or IN does not occur in that column in any table: the condition
                     matches no row.
  - null_problem:    a negative condition (<>, NOT IN, NOT LIKE) on an INNER JOINed table whose join key has NULLs, so
                     the join also drops rows with no linked value.
Applied by code (no model): pad_codes adds leading zeros to a digit literal compared with a column that the semantic
layer marks "always N digits".
"""
import json
import re
import sqlite3

from sqlglot import exp

from .common import FINAL_TIMEOUT_S, RICH_SCHEMA_DIR, db_path, execute, message_text
from .sql_tree import DIALECT, Scope, db_info, parse, selects

_SEM = None


def _semantic() -> dict:
    global _SEM
    if _SEM is None:
        _SEM = json.loads((RICH_SCHEMA_DIR / "semantic_layer.json").read_text(encoding="utf-8"))
    return _SEM


# ---------------------------------------------------------------- applied by code
def _code_lengths(db_id: str) -> dict:
    """{column name (lower case): N} for digit-code columns that always have N digits; names with two lengths are dropped."""
    out, bad = {}, set()
    for key, facts in _semantic().get(db_id, {}).items():
        for f in facts:
            m = re.search(r"always (\d+) digits", f)
            if m:
                c, n = key.split(".", 1)[1].lower(), int(m.group(1))
                if out.get(c, n) != n:
                    bad.add(c)
                out[c] = n
    return {c: n for c, n in out.items() if c not in bad}


def _runs(db_id: str, sql: str) -> bool:
    return execute(db_id, sql, FINAL_TIMEOUT_S, max_rows=1)[3] is None


def pad_codes(sql: str, db_id: str):
    lens = _code_lengths(db_id)
    if not lens:
        return None
    tree = parse(sql)
    if tree is None:
        return None
    changed = False

    def fix(lit, n):
        nonlocal changed
        v = str(lit.this)
        if isinstance(lit, exp.Literal) and v.isdigit() and len(v) < n:
            lit.replace(exp.Literal.string(v.zfill(n)))
            changed = True

    for node in list(tree.find_all(exp.EQ, exp.In)):
        if isinstance(node, exp.EQ):
            for col, lit in ((node.left, node.right), (node.right, node.left)):
                if isinstance(col, exp.Column) and col.name.lower() in lens:
                    fix(lit, lens[col.name.lower()])
        elif isinstance(node.this, exp.Column) and node.this.name.lower() in lens:
            for lit in node.expressions:
                fix(lit, lens[node.this.name.lower()])
    return tree.sql(dialect=DIALECT) if changed else None


def apply_pad_codes(sql: str, q: dict):
    """Returns (sql, ["pad_codes"]) when padding changed the SQL and the new SQL runs, else (sql, [])."""
    try:
        new = pad_codes(sql, q["db_id"])
    except Exception:  # noqa: BLE001  (unusual SQL: skip)
        new = None
    if new and new != sql and _runs(q["db_id"], new):
        return new, ["pad_codes"]
    return sql, []


# ---------------------------------------------------------------- asked back
READING_HEAD = re.compile(r"(^|\n)\W*reading\b\W*", re.I)


def reading_text(messages) -> str:
    """The Reading section of the agent's replies: accepts 'Reading:', '**Reading**', '## Reading', ..."""
    from langchain_core.messages import AIMessage
    for m in messages:
        if isinstance(m, AIMessage):
            t = message_text(m.content)
            h = READING_HEAD.search(t)
            if h:
                return t[h.start():]
    return ""


def reading_problem(reading: str, q: dict = None):
    if not reading:
        # --follow-given: sources are ranked only where two of them contradict each other (agent.READING_RULES_GIVEN).
        ranked = ("ranked only where two of them contradict each other" if (q or {}).get("_follow_given")
                  else "ranked")
        return ('Your replies have no "Reading:" section. Write it now as described in "How to read the question" '
                f"(ideas with two or more sources, quoted whole, {ranked}; the data facts you use), then reply with the "
                "final SQL in a ```sql code block.")
    return None


def _db_columns(db_id: str) -> dict:
    """{column name (lower case): [(table, real column name), ...]}"""
    conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        out = {}
        for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
            for r in conn.execute(f'PRAGMA table_info("{t}")').fetchall():
                out.setdefault(r[1].lower(), []).append((t, r[1]))
        return out
    finally:
        conn.close()


def absent_values(sql: str, db_id: str) -> list:
    """Text literals compared with = or IN to a column, where no table having that column holds the value.
    The column's table comes from its prefix (table or alias) when there is one, else every table with that column."""
    tree = parse(sql)
    if tree is None:
        return []
    alias = {(t.alias_or_name or "").lower(): t.name for t in tree.find_all(exp.Table)}
    cols = _db_columns(db_id)
    pairs = []
    for node in tree.find_all(exp.EQ, exp.In):
        if isinstance(node, exp.EQ):
            for col, lit in ((node.left, node.right), (node.right, node.left)):
                if isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string:
                    pairs.append((col, lit.this))
        elif isinstance(node.this, exp.Column):
            pairs += [(node.this, lit.this) for lit in node.expressions if isinstance(lit, exp.Literal) and lit.is_string]
    out = []
    conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        for col, val in pairs:
            owners = cols.get(col.name.lower(), [])
            if col.table and col.table.lower() in alias:
                owners = [o for o in owners if o[0].lower() == alias[col.table.lower()].lower()]
            if not owners:
                continue
            found = False
            for t, c in owners:
                try:
                    if conn.execute(f'SELECT 1 FROM "{t}" WHERE "{c}" = ? LIMIT 1', (val,)).fetchone():
                        found = True
                        break
                except sqlite3.Error:
                    found = True       # cannot check: do not claim it is absent
                    break
            if not found:
                out.append((" / ".join(f"{t}.{c}" for t, c in owners), val))
    finally:
        conn.close()
    return sorted(set(out))


def _given(msg: str, q: dict) -> str:
    """--follow-given (q["_follow_given"]): what decides is the question, the evidence and the schema descriptions, and
    an item of the specification that decides the point is followed (the rules the SQL step got). Flag off: unchanged."""
    if not q.get("_follow_given"):
        return msg
    for old in ("decide from the question.", "Decide from the question whether"):
        if old in msg:
            new = old.replace("from the question", "from what the question, the evidence and the schema descriptions say")
            return msg.replace(old, new, 1) + " If an item of the specification decides this, follow that item."
    raise AssertionError(msg)


def absent_problem(sql: str, q: dict):
    hits = absent_values(sql, q["db_id"])
    if not hits:
        return None
    return _given(("Fact from the data: " + "; ".join(f"the value {v!r} does not occur in column {c}" for c, v in hits[:4])
                   + ", so that condition matches no row. Check how the value is stored (run_sql) and decide from the "
                     "question. If the condition is right, keep it."), q)


def _neg_column(node):
    """The negated column in `col <> v`, `NOT col IN (...)`, `NOT col LIKE ...`."""
    if isinstance(node, exp.NEQ):
        for side in (node.left, node.right):
            if isinstance(side, exp.Column):
                return side
    if isinstance(node, exp.Not) and isinstance(node.this, (exp.In, exp.Like)) and isinstance(node.this.this, exp.Column):
        return node.this.this
    return None


def null_join_variant(sql: str, q: dict):
    """The SQL with each such INNER JOIN made LEFT and the negative condition widened to keep unlinked rows,
    or None when no negative condition sits on an INNER JOIN whose key has NULLs. Used only to detect the case."""
    tree = parse(sql)
    if tree is None:
        return None
    info = db_info(q["db_id"])
    conn = None
    changed = False
    for sel in selects(tree):
        sc = Scope(sel, info)
        for node in list(sel.find_all(exp.NEQ, exp.Not)):
            col = _neg_column(node)
            if col is None or not col.table:
                continue
            alias = col.table.lower()
            for j in sel.args.get("joins") or []:
                tbl = j.this
                if not isinstance(tbl, exp.Table) or (tbl.alias_or_name or "").lower() != alias:
                    continue
                if j.args.get("side") or (j.args.get("kind") or "").upper() not in ("", "INNER"):
                    continue
                on = j.args.get("on")
                if not (isinstance(on, exp.EQ) and isinstance(on.left, exp.Column) and isinstance(on.right, exp.Column)):
                    continue
                mine, other = (on.left, on.right) if (on.left.table or "").lower() == alias else (on.right, on.left)
                ro = sc.resolve(other)
                if ro is None or (other.table or "").lower() == alias:
                    continue
                conn = conn or sqlite3.connect(f"file:{db_path(q['db_id']).as_posix()}?mode=ro", uri=True)
                n_null = conn.execute(f'SELECT COUNT(*) FROM "{info.tables[ro[0]]}" WHERE "{ro[1]}" IS NULL').fetchone()[0]
                if n_null == 0:
                    continue
                j.set("side", "LEFT")
                j.set("kind", None)
                node.replace(exp.Paren(this=exp.Or(this=node.copy(), expression=exp.Is(this=mine.copy(), expression=exp.Null()))))
                changed = True
                break
    if conn:
        conn.close()
    return tree.sql(dialect=DIALECT) if changed else None


def null_problem(sql: str, q: dict):
    try:
        alt = null_join_variant(sql, q)
    except Exception:  # noqa: BLE001
        alt = None
    if not alt:
        return None
    return _given(("Your final SQL excludes something with a condition on a joined table, but the join key has NULL "
                   "values, so the INNER JOIN also drops rows that have no linked value at all. Decide from the question "
                   "whether rows with no linked value should be kept, then reply with the final SQL in a ```sql code "
                   "block. If your SQL is right, reply with the same SQL again."), q)
