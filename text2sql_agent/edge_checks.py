"""Edge-case checks on one SQL query, run on the real data. Code only, no model calls.

Each check takes ONE SQL query and runs it. It returns a fact only when the edge case really occurs in that query's
result; otherwise it returns nothing (an empty list). No check rewrites the SQL: when another reading can be written
in code, the check attaches the SQL for that reading (alt_sql) and its result, so that the decider (decide.py) can see
what the question says.

Checks (the letter is the error-label class used during development):
  stored_copy   J  a stored-copy column (schemas/derived_columns_for_checks.json) versus recomputing it from its
                   parts, resolved to the right table.
  contained     D  a filter value (= or IN) that appears as a separate word or list item inside other values of the
                   SAME column of the SAME table (any length, except all-digit values). Catches list cells ('B' in 'B,G').
  join_fanout   B  after the joins, rows of one table are repeated while a non-DISTINCT COUNT/SUM/AVG is computed over
                   that table's columns; or COUNT(*) where no table has exactly one row per joined row.
  non_key_join  H  two tables matched on a column pair that is not a key, while the schema has a key between them.
  blank_values  C  a filtered/aggregated/ordered column with NULL or empty/blank text that the SQL does not handle,
                   where leaving them out (or, under a negation, keeping NULL rows) changes the result.
  zero_match    E  GROUP BY on a column of the root table with an INNER JOIN: groups with no matching row are lost.
  tie_cutoff    K  ORDER BY ... LIMIT n cuts between rows with equal ordering values.
  value_form    A  an output column is a stored column wrapped in CAST/LOWER/UPPER/ROUND/TRIM, and removing the
                   wrapper changes the result.
  null_output      an output column that is NULL in every result row (a fact only, no alternative SQL).
There is no check for G (two sources for the same concept): no way to prove it from data was found; the
specification handles it.

    from text2sql_agent.edge_checks import all_checks
    facts = all_checks(sql, q)            # [{kind, where, fact, alt_sql, base, alt}]
"""
import json
import re
import sqlite3
from functools import lru_cache

import sqlglot
from sqlglot import exp

from .common import FINAL_TIMEOUT_S, RICH_SCHEMA_DIR, db_path, execute
from .sql_tree import DIALECT, Scope, db_info, in_join_on, own_nodes, parse, selects

DERIVED = json.loads((RICH_SCHEMA_DIR / "derived_columns_for_checks.json").read_text(encoding="utf-8"))
MAX_DISTINCT = 5000          # columns with more distinct values are not searched for containing values
PLACEHOLDERS = ("nan", "none", "null", "n/a", "na", "-", "?")
SHOW_ROWS = 5
# null_output has no alternative SQL: in selection it is only a fact attached to a candidate.
KINDS = ("stored_copy", "contained", "join_fanout", "non_key_join", "blank_values", "zero_match", "tie_cutoff",
         "value_form", "null_output")


# ---------------------------------------------------------------- helpers
def run(db_id: str, sql: str):
    """(columns, rows), or None on error."""
    cols, rows, _, err = execute(db_id, sql, FINAL_TIMEOUT_S, max_rows=None)
    return None if err else (list(cols), list(rows))


def same(a, b) -> bool:
    """Compare as the BIRD scorer does: same set of rows."""
    return a is not None and b is not None and set(a[1]) == set(b[1])


def show(res, n: int = SHOW_ROWS) -> str:
    if res is None:
        return "(error)"
    cols, rows = res
    head = [" | ".join(repr(v) for v in r) for r in rows[:n]]
    more = f"\n... ({len(rows)} rows in total)" if len(rows) > n else f"\n({len(rows)} rows)"
    return f"columns: {cols}\n" + "\n".join(head) + more


def _sql(node) -> str:
    return node.sql(dialect=DIALECT)


def _real(info, table_lower: str, col_lower: str):
    """Original-case (table, column)."""
    return info.tables[table_lower], info.columns[table_lower][col_lower]


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fact(kind, where, fact, base, alt_sql=None, alt=None, base_label="as written", alt_label=None) -> dict:
    return {"kind": kind, "where": where, "fact": fact, "base_label": base_label, "base": base,
            "alt_sql": alt_sql, "alt_label": alt_label, "alt": alt}


def _variant(sql: str, edit):
    """Parse a fresh tree, call edit(tree) -> True if it changed something; return the new SQL or None."""
    tree = parse(sql)
    if tree is None:
        return None
    try:
        return _sql(tree) if edit(tree) else None
    except Exception:  # noqa: BLE001  (unusual SQL: skip)
        return None


@lru_cache(maxsize=4096)
def _distinct_text(db_id: str, table: str, col: str):
    conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        vals = [r[0] for r in conn.execute(
            f"SELECT DISTINCT {_ident(col)} FROM {_ident(table)} WHERE typeof({_ident(col)})='text' LIMIT {MAX_DISTINCT + 1}")]
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return None if len(vals) > MAX_DISTINCT else tuple(vals)


@lru_cache(maxsize=4096)
def _blank_counts(db_id: str, table: str, col: str):
    c = _ident(col)
    ph = ", ".join(f"'{p}'" for p in PLACEHOLDERS)
    conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        r = conn.execute(f"SELECT SUM({c} IS NULL), SUM(typeof({c})='text' AND TRIM({c})=''), "
                         f"SUM(typeof({c})='text' AND LOWER(TRIM({c})) IN ({ph})) FROM {_ident(table)}").fetchone()
        ex = [x[0] for x in conn.execute(f"SELECT DISTINCT {c} FROM {_ident(table)} WHERE typeof({c})='text' "
                                         f"AND LOWER(TRIM({c})) IN ({ph}) LIMIT 5")]
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return {"null": r[0] or 0, "empty": r[1] or 0, "placeholder": r[2] or 0, "placeholder_values": ex}


def _top_select(tree):
    """The outer SELECT, or None when the root is not a plain SELECT (UNION, CTE...)."""
    if isinstance(tree, exp.Select):
        return tree
    return None


# ---------------------------------------------------------------- J. stored copies
def recompute_sql(sql: str, q: dict, only=None):
    """Replace each stored-copy column with the expression computing it from its parts, resolved to the right table.
    only: set of "table.column" (original case) to replace; None = every stored copy.
    Returns (new sql, [table.column replaced]) or (None, [])."""
    db = q["db_id"]
    if db not in DERIVED:
        return None, []
    info = db_info(db)
    touched = []

    def edit(tree):
        for _ in range(3):                      # chains: a part of a stored copy may itself be a stored copy
            changed = False
            for sel in selects(tree):
                sc = Scope(sel, info)
                for col in [n for n in own_nodes(sel) if isinstance(n, exp.Column)]:
                    r = sc.resolve(col)
                    if r is None:
                        continue
                    t, c = _real(info, *r)
                    rule = DERIVED[db].get(t, {}).get(c)
                    if not rule or (only is not None and f"{t}.{c}" not in only):
                        continue
                    pre = f"{_ident(col.table)}." if col.table else ""
                    a, b = pre + _ident(rule["a"]), pre + _ident(rule["b"])
                    expr = {"a/b": f"(1.0 * {a} / NULLIF({b}, 0))", "a/b*100": f"(1.0 * {a} / NULLIF({b}, 0) * 100)",
                            "a*b": f"({a} * {b})"}[rule["op"]]
                    col.replace(sqlglot.parse_one(expr, read=DIALECT))
                    touched.append(f"{t}.{c}")
                    changed = True
            if not changed:
                break
        return bool(touched)

    new = _variant(sql, edit)
    return (new, sorted(set(touched))) if new else (None, [])


def check_stored_copy(sql: str, q: dict, base=None) -> list:
    """One fact per stored-copy column whose recomputation alone changes the result (kept or recomputed per column)."""
    _all, touched = recompute_sql(sql, q)
    out = []
    for col in touched:
        new, _ = recompute_sql(sql, q, only={col})
        if not new:
            continue
        base = base if base is not None else run(q["db_id"], sql)
        alt = run(q["db_id"], new)
        if alt is None or base is None or same(base, alt):
            continue
        t, c = col.split(".", 1)
        r = DERIVED[q["db_id"]][t][c]
        form = {"a/b": f"{r['a']!r} / {r['b']!r}", "a/b*100": f"{r['a']!r} / {r['b']!r} * 100",
                "a*b": f"{r['a']!r} * {r['b']!r}"}[r["op"]]
        out.append(_fact("stored_copy", col,
                         f"Column {col} is a stored copy of {form} (equal within 0.01% in at least 99% of the rows checked). "
                         "Using the stored value and computing it from its parts give different results.",
                         base, new, alt, base_label="stored value", alt_label="computed from its parts")
                   | {"params": {"column": col}})
    return out


# ---------------------------------------------------------------- D. values contained in other values
def _string_filters(sel, sc):
    """[(node, column, text literal, table lower, column lower)] for `col = 'x'` and `col IN ('x', ...)` in this SELECT."""
    out = []
    for n in own_nodes(sel):
        if isinstance(n, exp.EQ):
            for col, lit in ((n.left, n.right), (n.right, n.left)):
                if isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string:
                    r = sc.resolve(col)
                    if r:
                        out.append((n, col, lit.this, *r))
        elif isinstance(n, exp.In) and isinstance(n.this, exp.Column):
            r = sc.resolve(n.this)
            if r:
                out += [(n, n.this, lit.this, *r) for lit in n.expressions if isinstance(lit, exp.Literal) and lit.is_string]
    return out


def containing_values(db_id: str, table: str, col: str, value: str):
    """Other values of the same column that contain value as a separate word (case-insensitive). All-digit values are skipped."""
    if not value or value.isdigit():
        return []
    vals = _distinct_text(db_id, table, col)
    if not vals:
        return []
    pat = re.compile(r"(^|\W)" + re.escape(value.lower()) + r"($|\W)")
    return [v for v in vals if v != value and pat.search(v.lower())]


def broaden_sql(sql: str, q: dict, table: str, col: str, value: str, extra: list):
    """Replace the exact match on `value` for table.column with a match on value plus the extra values."""
    info = db_info(q["db_id"])

    def edit(tree):
        for sel in selects(tree):
            sc = Scope(sel, info)
            for n, c, v, t, cl in _string_filters(sel, sc):
                if v == value and _real(info, t, cl) == (table, col):
                    lits = [exp.Literal.string(x) for x in [value] + extra]
                    if isinstance(n, exp.EQ):
                        n.replace(exp.In(this=c.copy(), expressions=lits))
                    else:
                        have = {e.this for e in n.expressions if isinstance(e, exp.Literal)}
                        n.set("expressions", list(n.expressions) + [x for x in lits if x.this not in have])
                    return True
        return False

    return _variant(sql, edit)


def check_contained(sql: str, q: dict, base=None) -> list:
    tree = parse(sql)
    if tree is None:
        return []
    info = db_info(q["db_id"])
    seen, out = set(), []
    for sel in selects(tree):
        sc = Scope(sel, info)
        for _n, _c, v, t, cl in _string_filters(sel, sc):
            table, col = _real(info, t, cl)
            if (table, col, v) in seen:
                continue
            seen.add((table, col, v))
            extra = containing_values(q["db_id"], table, col, v)
            if not extra:
                continue
            new = broaden_sql(sql, q, table, col, v, extra)
            if not new:
                continue
            base = base if base is not None else run(q["db_id"], sql)
            alt = run(q["db_id"], new)
            if alt is None or base is None or same(base, alt):
                continue
            # State both sides (values added / values not counted), and avoid the word "contain", which a question may
            # use with another meaning ("merely contains the word ...").
            shown = ", ".join(repr(x) for x in extra[:8]) + (f", ... ({len(extra)} values in all)" if len(extra) > 8 else "")
            inside = [x for x in (_distinct_text(q["db_id"], table, col) or ())
                      if x != v and x not in extra and v.lower() in x.lower()]
            not_counted = (f" Stored values where {v!r} appears only inside a longer word are matched by neither option, "
                           f"e.g. {', '.join(repr(x) for x in inside[:5])}." if inside else "")
            out.append(_fact("contained", f"{table}.{col} = {v!r}",
                             f"Column {table}.{col}: the SQL matches only the exact stored value {v!r}. Other stored values "
                             f"of this column have {v!r} as a separate word or list item (not inside a longer word), "
                             f"ignoring case: {shown}. Option B also matches those values; the two options give different "
                             f"results.{not_counted}",
                             base, new, alt, base_label=f"only the exact value {v!r}",
                             alt_label=f"{v!r} plus the values that have {v!r} as a separate word or list item")
                       | {"params": {"table": table, "column": col, "value": v, "extra": extra}})
    return out


# ---------------------------------------------------------------- B. joins that repeat rows
def _value_columns(node) -> list:
    """Columns that produce the aggregated VALUE: inside CASE/IIF only the result branches (THEN/ELSE), not the
    condition columns. SUM(CASE WHEN x = 1 THEN 1 ELSE 0 END) has no value column: it counts rows."""
    if node is None:
        return []
    if isinstance(node, exp.Case):
        out = []
        for branch in node.args.get("ifs") or []:
            out += _value_columns(branch.args.get("true"))
        return out + _value_columns(node.args.get("default"))
    if isinstance(node, exp.If):
        return _value_columns(node.args.get("true")) + _value_columns(node.args.get("false"))
    if isinstance(node, exp.Column):
        return [node]
    out = []
    for child in node.iter_expressions():
        out += _value_columns(child)
    return out


def _aggregates(sel):
    """[(aggregate node, value column, or None when the aggregate counts rows)] without DISTINCT, in this SELECT only."""
    out = []
    for n in own_nodes(sel):
        if isinstance(n, (exp.Count, exp.Sum, exp.Avg)):
            arg = n.this
            if isinstance(arg, exp.Distinct):
                continue
            cols = [] if arg is None or isinstance(arg, exp.Star) else _value_columns(arg)
            if isinstance(n, exp.Count) and arg is not None and not isinstance(arg, exp.Star):
                cols = list(arg.find_all(exp.Column))   # COUNT(col): counts the rows where col is set
            out += [(n, c) for c in cols] or [(n, None)]
    return out


def check_join_fanout(sql: str, q: dict, base=None) -> list:
    tree = parse(sql)
    if tree is None:
        return []
    info = db_info(q["db_id"])
    out = []
    for k, sel in enumerate(selects(tree)):
        if not sel.args.get("joins"):
            continue
        sc = Scope(sel, info)
        if sc.has_derived:
            continue
        aggs = _aggregates(sel)
        if not aggs:
            continue
        aliases = [a for a, t in sc.alias.items() if t]
        probe = sel.copy()
        for key in ("group", "having", "order", "limit", "offset", "distinct"):
            probe.set(key, None)
        probe.set("expressions", [sqlglot.parse_one("COUNT(*)", read=DIALECT)]
                  + [sqlglot.parse_one(f"COUNT(DISTINCT {_ident(a)}.rowid)", read=DIALECT) for a in aliases])
        res = run(q["db_id"], _sql(probe))
        if res is None or not res[1] or not res[1][0][0]:
            continue                            # correlated subquery (cannot run alone) or no rows
        total, per = res[1][0][0], dict(zip(aliases, res[1][0][1:]))
        repeated = {a: n for a, n in per.items() if n < total}
        if not repeated:
            continue
        lines = []
        for node, col in aggs:
            if col is None:
                if all(n < total for n in per.values()):
                    lines.append(f"{_sql(node)} counts {total} joined rows, but no table has one row per joined row: "
                                 + ", ".join(f"{sc.alias[a]} ({a}) has {n} distinct rows" for a, n in per.items()))
                continue
            r = sc.resolve(col)
            al = (col.table or "").lower() or next((a for a, t in sc.alias.items() if r and t == r[0]), None)
            if r and al in repeated and repeated[al]:
                lines.append(f"{_sql(node)} is computed over {total} joined rows, but they hold only {repeated[al]} distinct "
                             f"rows of {info.tables[r[0]]} ({al}); each such row is used {total / repeated[al]:.2f} times on average")
        if lines:
            where = "main query" if k == 0 else f"subquery {k}"
            out.append(_fact("join_fanout", where, f"In the {where}, after the joins and filters: " + "; ".join(dict.fromkeys(lines)) + ".",
                             base if base is not None else run(q["db_id"], sql)))
    return out


# ---------------------------------------------------------------- H. joins not on a key
def _key_pairs(info, a, b) -> list:
    return [tuple(p) for p in info.join_pairs if len(p) == 2 and {x[0] for x in p} == {a[0], b[0]}]


def _matches(tree, info):
    """Places where rows of two tables are matched on a column pair: [(node, (table, column), (table, column), kind)].
    Covers a.x = b.y (in ON or WHERE) and a.x IN (SELECT b.y FROM b ...)."""
    out = []
    for sel in selects(tree):
        sc = Scope(sel, info)
        for n in own_nodes(sel):
            if isinstance(n, exp.EQ) and isinstance(n.left, exp.Column) and isinstance(n.right, exp.Column):
                a, b = sc.resolve(n.left), sc.resolve(n.right)
                if a and b and a[0] != b[0]:
                    out.append((n, a, b, "join" if in_join_on(n) else "where"))
            elif isinstance(n, exp.In) and isinstance(n.this, exp.Column) and isinstance(n.args.get("query"), exp.Expression):
                sub = n.args["query"]
                sub = sub.this if isinstance(sub, exp.Subquery) else sub
                if isinstance(sub, exp.Select) and len(sub.expressions) == 1 and isinstance(sub.expressions[0], exp.Column):
                    a, b = sc.resolve(n.this), Scope(sub, info).resolve(sub.expressions[0])
                    if a and b and a[0] != b[0]:
                        out.append((n, a, b, "in"))
    return out


def check_non_key_join(sql: str, q: dict, base=None) -> list:
    """Two tables matched on a non-key column pair while the schema has a key between exactly these two tables.
    The other reading (match on the key) is attached only when it can be written safely: an equality with table
    prefixes on both sides, and exactly one key in the schema."""
    tree = parse(sql)
    if tree is None:
        return []
    info = db_info(q["db_id"])
    out = []
    for n, a, b, how in _matches(tree, info):
        if frozenset((a, b)) in info.join_pairs:
            continue
        keys = _key_pairs(info, a, b)
        if not keys:
            continue                        # no key between the two tables in the schema: nothing to prove
        keys_txt = "; ".join(" = ".join(".".join(_real(info, *x)) for x in kp) for kp in keys)
        alt_sql, alt = None, None
        if how != "in" and len(keys) == 1 and n.left.table and n.right.table:
            (k1, k2) = keys[0]
            ka, kb = (k1, k2) if k1[0] == a[0] else (k2, k1)
            cond = (f"{_ident(n.left.table)}.{_ident(_real(info, *ka)[1])} = "
                    f"{_ident(n.right.table)}.{_ident(_real(info, *kb)[1])}")
            target = _sql(n)
            alt_sql = _variant(sql, lambda tr, target=target, cond=cond: _replace_first(tr, target, cond))
            alt = run(q["db_id"], alt_sql) if alt_sql else None
        elif how == "in" and len(keys) == 1:
            (k1, k2) = keys[0]
            ka, kb = (k1, k2) if k1[0] == a[0] else (k2, k1)
            target = _sql(n)

            def swap(tr, target=target, ka=ka, kb=kb):
                for m in tr.find_all(exp.In):
                    if _sql(m) == target:
                        m.this.set("this", exp.to_identifier(_real(info, *ka)[1], quoted=True))
                        sub = m.args["query"]
                        sub = sub.this if isinstance(sub, exp.Subquery) else sub
                        sub.expressions[0].set("this", exp.to_identifier(_real(info, *kb)[1], quoted=True))
                        return True
                return False

            alt_sql = _variant(sql, swap)
            alt = run(q["db_id"], alt_sql) if alt_sql else None
        base = base if base is not None else run(q["db_id"], sql)
        if alt is not None and same(base, alt):
            continue                            # matching on the key gives the same result: no effect
        out.append(_fact("non_key_join", _sql(n),
                         f"The condition {_sql(n)} matches rows of {_real(info, *a)[0]} and {_real(info, *b)[0]} by "
                         f"{'.'.join(_real(info, *a))} and {'.'.join(_real(info, *b))}, which is not a key relation of the "
                         f"schema; the schema relates these tables through {keys_txt}.",
                         base, alt_sql if alt is not None else None, alt, alt_label="matched on the schema key"))
    return out


def _replace_first(tree, target_sql: str, new_sql: str) -> bool:
    for n in tree.find_all(exp.EQ):
        if _sql(n) == target_sql:
            n.replace(sqlglot.parse_one(new_sql, read=DIALECT))
            return True
    return False


# ---------------------------------------------------------------- C. NULL, blank and placeholder values
_NEG = (exp.NEQ,)


def _used_columns(sel):
    """Columns used in WHERE, aggregates and ORDER BY of this SELECT: [(column, role)]."""
    out = []
    where = sel.args.get("where")
    if where is not None:
        out += [(c, "filter") for c in where.find_all(exp.Column) if c.find_ancestor(exp.Select) is sel]
    for n in own_nodes(sel):
        if isinstance(n, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)) and n.this is not None:
            out += [(c, "aggregate") for c in n.this.find_all(exp.Column)]
    order = sel.args.get("order")
    if order is not None:
        out += [(c, "order") for c in order.find_all(exp.Column) if c.find_ancestor(exp.Select) is sel]
    return out


def _handled(tree, info, table: str, cname: str) -> bool:
    """The SQL already handles NULL / empty text of this column somewhere (IS [NOT] NULL, compare with '', COALESCE,
    IFNULL, TRIM): the writer decided, so it is not a missed edge case."""
    for sel in selects(tree):
        sc = Scope(sel, info)
        for n in own_nodes(sel):
            cols = []
            if isinstance(n, exp.Is):
                cols = [n.this]
            elif isinstance(n, (exp.EQ, exp.NEQ)):
                for c, lit in ((n.left, n.right), (n.right, n.left)):
                    if isinstance(lit, exp.Literal) and lit.is_string and not lit.this.strip():
                        cols.append(c)
            elif isinstance(n, (exp.Coalesce, exp.Trim)) or (isinstance(n, exp.Anonymous) and n.name.upper() == "IFNULL"):
                cols = list(n.find_all(exp.Column))
            for c in cols:
                if isinstance(c, exp.Column):
                    r = sc.resolve(c)
                    if r and _real(info, *r) == (table, cname):
                        return True
    return False


def _handled_kinds(tree, info, table: str, cname: str) -> set:
    """Like _handled, split into two kinds: "null" (IS [NOT] NULL, COALESCE, IFNULL) and "blank" (compare with '' / TRIM)."""
    kinds = set()
    for sel in selects(tree):
        sc = Scope(sel, info)
        for n in own_nodes(sel):
            found = []
            if isinstance(n, exp.Is):
                found = [(n.this, "null")]
            elif isinstance(n, (exp.EQ, exp.NEQ)):
                for c, lit in ((n.left, n.right), (n.right, n.left)):
                    if isinstance(lit, exp.Literal) and lit.is_string and not lit.this.strip():
                        found += [(x, "blank") for x in ([c] if isinstance(c, exp.Column) else list(c.find_all(exp.Column)))]
            elif isinstance(n, exp.Trim):
                found = [(c, "blank") for c in n.find_all(exp.Column)]
            elif isinstance(n, exp.Coalesce) or (isinstance(n, exp.Anonymous) and n.name.upper() == "IFNULL"):
                found = [(c, "null") for c in n.find_all(exp.Column)]
            for c, kind in found:
                if isinstance(c, exp.Column):
                    r = sc.resolve(c)
                    if r and _real(info, *r) == (table, cname):
                        kinds.add(kind)
    return kinds


def _partial_missing(sql: str, q: dict, info, table: str, cname: str, cnt: dict, base) -> list:
    """The column holds both NULL and blank text, and the SQL treats only one of them as "no value". Try both:
    - only "col IS NULL" (including NOT ... IS NULL): replaced by (col IS NULL OR TRIM(col) = '');
    - only "col = ''" / "TRIM(col) = ''": replaced by (... OR col IS NULL).
    A fact is returned when the result changes. Placeholder strings ('NaN'...) are not guessed."""
    tree = parse(sql)
    if tree is None or base is None:
        return []
    kinds = _handled_kinds(tree, info, table, cname)
    if kinds not in ({"null"}, {"blank"}):
        return []

    def edit(tr):
        targets = []
        for sel in selects(tr):
            sc = Scope(sel, info)
            for n in own_nodes(sel):
                if kinds == {"null"} and isinstance(n, exp.Is) and isinstance(n.this, exp.Column) \
                        and isinstance(n.expression, exp.Null):
                    r = sc.resolve(n.this)
                    if r and _real(info, *r) == (table, cname):
                        ref = _sql(n.this)
                        targets.append((n, f"({ref} IS NULL OR TRIM({ref}) = '')"))
                elif kinds == {"blank"} and isinstance(n, exp.EQ):
                    for c, lit in ((n.left, n.right), (n.right, n.left)):
                        if isinstance(lit, exp.Literal) and lit.is_string and not lit.this.strip():
                            col = c if isinstance(c, exp.Column) else next(c.find_all(exp.Column), None)
                            r = sc.resolve(col) if col is not None else None
                            if r and _real(info, *r) == (table, cname):
                                targets.append((n, f"({_sql(n)} OR {_sql(col)} IS NULL)"))
                                break
        for n, new_sql in targets:
            n.replace(sqlglot.parse_one(new_sql, read=DIALECT))
        return bool(targets)

    new = _variant(sql, edit)
    alt = run(q["db_id"], new) if new else None
    if alt is None or same(base, alt):
        return []
    half, other = ("NULL", "empty or blank text") if kinds == {"null"} else ("empty or blank text", "NULL")
    return [_fact("blank_values", f"{table}.{cname} (NULL and blank)",
                  f"Column {table}.{cname} has {cnt['null']} NULL values and {cnt['empty']} empty or blank text values "
                  f"(text that is empty or only spaces) in its table. The SQL treats {half} as 'no value' but not {other}; "
                  f"treating both as 'no value' changes the result.",
                  base, new, alt, base_label=f"only {half} counts as no value",
                  alt_label="both NULL and empty or blank text count as no value")]


def _only_equality(tree, info, table: str, cname: str) -> bool:
    """Every use of this column (except column = column joins) is = or IN with non-empty literals."""
    uses = 0
    for sel in selects(tree):
        sc = Scope(sel, info)
        for c in [n for n in own_nodes(sel) if isinstance(n, exp.Column)]:
            r = sc.resolve(c)
            if not r or _real(info, *r) != (table, cname):
                continue
            uses += 1
            p = c.parent
            if isinstance(p, exp.EQ):
                other = p.right if p.left is c else p.left
                if isinstance(other, exp.Literal) and str(other.this).strip():
                    continue
                if isinstance(other, exp.Column):
                    continue                # a join
            if isinstance(p, exp.In) and p.this is c and p.expressions and all(
                    isinstance(e, exp.Literal) and str(e.this).strip() for e in p.expressions):
                continue
            return False
    return uses > 0


def check_blank_values(sql: str, q: dict, base=None) -> list:
    """Only NULL and empty/all-space text: the two things code can prove carry no content.
    Text that looks like a placeholder ('NaN', 'None'...) is NOT treated as missing (code cannot prove it: '-' or 'na'
    may be real values); it is only mentioned in the fact for the decider."""
    tree = parse(sql)
    if tree is None:
        return []
    info = db_info(q["db_id"])
    out, seen = [], set()
    # Half-handled "no value": the SQL handles only NULL, or only blank text, while the column has both.
    # Every place in the query is considered (JOIN ... ON included), once per column.
    done_partial = set()
    for sel in selects(tree):
        sc = Scope(sel, info)
        for n in own_nodes(sel):
            cols = [n.this] if isinstance(n, exp.Is) else \
                [c for c in (n.left, n.right) if isinstance(c, exp.Column)] if isinstance(n, exp.EQ) else []
            for c in cols:
                r = sc.resolve(c) if isinstance(c, exp.Column) else None
                if r is None:
                    continue
                tc = _real(info, *r)
                if tc in done_partial:
                    continue
                done_partial.add(tc)
                cnt = _blank_counts(q["db_id"], *tc)
                if cnt and cnt["null"] and cnt["empty"]:
                    base = base if base is not None else run(q["db_id"], sql)
                    out += _partial_missing(sql, q, info, tc[0], tc[1], cnt, base)
    for k, sel in enumerate(selects(tree)):
        sc = Scope(sel, info)
        for col, role in _used_columns(sel):
            r = sc.resolve(col)
            if r is None:
                continue
            table, cname = _real(info, *r)
            if (k, table, cname) in seen:
                continue
            seen.add((k, table, cname))
            cnt = _blank_counts(q["db_id"], table, cname)
            if not cnt or not (cnt["null"] or cnt["empty"]) or _handled(tree, info, table, cname):
                continue
            if role == "filter" and _only_equality(tree, info, table, cname):
                continue                    # = 'x' / IN ('x', ...) with a non-empty x never matches NULL or empty cells
            ref = _sql(col)
            cond = f"({ref} IS NOT NULL AND TRIM({ref}) <> '')"

            def add_where(tr, k=k, cond=cond):
                s = selects(tr)[k]
                s.where(sqlglot.parse_one(cond, read=DIALECT), copy=False)
                return True

            new = _variant(sql, add_where)
            base = base if base is not None else run(q["db_id"], sql)
            alt = run(q["db_id"], new) if new else None
            parts = []
            if cnt["null"]:
                parts.append(f"{cnt['null']} NULL")
            if cnt["empty"]:
                parts.append(f"{cnt['empty']} empty or blank text")
            desc = f"Column {table}.{cname} (used in a {role}) has " + " and ".join(parts) + " values in its table"
            if cnt["placeholder"]:
                desc += (f" (it also stores {cnt['placeholder']} text values such as "
                         f"{', '.join(repr(x) for x in cnt['placeholder_values'])}, which may or may not be real values)")
            if alt is not None and base is not None and not same(base, alt):
                out.append(_fact("blank_values", f"{table}.{cname}",
                                 desc + "; leaving the NULL and empty rows out changes the result.",
                                 base, new, alt, alt_label=f"rows with NULL or empty {cname} left out"))
            # a negation on a column with NULLs silently drops the NULL rows
            for n in own_nodes(sel):
                if isinstance(n, _NEG) and col in (n.left, n.right) and cnt["null"]:
                    target = _sql(n)
                    new2 = _variant(sql, lambda tr, target=target, ref=ref: _replace_first_any(
                        tr, target, f"({target} OR {ref} IS NULL)"))
                    alt2 = run(q["db_id"], new2) if new2 else None
                    if alt2 is not None and base is not None and not same(base, alt2):
                        out.append(_fact("blank_values", f"{table}.{cname} (negation)",
                                         desc + f"; the condition {target} silently drops the rows where it is NULL, "
                                                "and keeping them changes the result.",
                                         base, new2, alt2, alt_label=f"rows with NULL {cname} kept"))
    return out


def _replace_first_any(tree, target_sql: str, new_sql: str) -> bool:
    for n in tree.find_all(exp.NEQ):
        if _sql(n) == target_sql:
            n.replace(sqlglot.parse_one(new_sql, read=DIALECT))
            return True
    return False


# ---------------------------------------------------------------- E. groups lost because nothing matches
def check_zero_match(sql: str, q: dict, base=None) -> list:
    tree = parse(sql)
    if tree is None:
        return []
    info = db_info(q["db_id"])
    out = []
    for k, sel in enumerate(selects(tree)):
        group = sel.args.get("group")
        joins = sel.args.get("joins") or []
        frm = sel.args.get("from_") or sel.args.get("from")
        if group is None or not joins or frm is None or not isinstance(frm.this, exp.Table):
            continue
        if any(j.args.get("side") for j in joins):
            continue                            # already has a LEFT/RIGHT JOIN
        sc = Scope(sel, info)
        root = (frm.this.alias_or_name or frm.this.name).lower()
        keys = [c for e in group.expressions for c in e.find_all(exp.Column)]
        if not keys or any((c.table or "").lower() != root and (sc.resolve(c) or (None,))[0] != sc.alias.get(root) for c in keys):
            continue                            # only when grouping by columns of the root table in FROM

        def to_left(tr, k=k):
            for j in selects(tr)[k].args.get("joins") or []:
                j.set("side", "LEFT")
                j.set("kind", None)
            return True

        new = _variant(sql, to_left)
        base = base if base is not None else run(q["db_id"], sql)
        alt = run(q["db_id"], new) if new else None
        if alt is None or base is None or same(base, alt) or len(alt[1]) <= len(base[1]):
            continue
        extra = [r for r in alt[1] if r not in set(base[1])]
        out.append(_fact("zero_match", f"GROUP BY {', '.join(_sql(c) for c in keys)}",
                         f"Grouping by {', '.join(_sql(c) for c in keys)} with INNER JOIN drops the groups that have no "
                         f"matching row in the joined table(s): with LEFT JOIN there are {len(alt[1])} result rows instead of "
                         f"{len(base[1])}, for example {extra[:3]}.",
                         base, new, alt, alt_label="groups with no matching rows kept (LEFT JOIN)"))
    return out


# ---------------------------------------------------------------- K. ties at the cut-off
def check_tie_cutoff(sql: str, q: dict, base=None) -> list:
    tree = parse(sql)
    if tree is None:
        return []
    out = []
    for k, sel in enumerate(selects(tree)):
        order, limit = sel.args.get("order"), sel.args.get("limit")
        if order is None or limit is None or sel.args.get("distinct"):
            continue
        try:
            n = int(_sql(limit.expression))
        except (ValueError, AttributeError):
            continue
        off = sel.args.get("offset")
        o = int(_sql(off.expression)) if off is not None and _sql(off.expression).isdigit() else 0
        # Ordering values of each row: a key that is an output alias uses that column; any other key is added as a helper column.
        probe = sel.copy()
        exprs = list(probe.expressions)
        aliases = {e.alias.lower(): i for i, e in enumerate(exprs) if isinstance(e, exp.Alias)}
        idx = []
        for e in order.expressions:
            key = e.this
            if isinstance(key, exp.Column) and not key.table and key.name.lower() in aliases:
                idx.append(aliases[key.name.lower()])
            else:
                idx.append(len(exprs))
                exprs.append(key.copy())
        probe.set("expressions", exprs)
        probe.set("limit", sqlglot.parse_one(f"SELECT 1 LIMIT {o + n + 50}", read=DIALECT).args["limit"])
        probe.set("offset", None)
        res = run(q["db_id"], _sql(probe))
        if res is None or len(res[1]) <= o + n:
            continue
        rows = [tuple(r[i] for i in idx) for r in res[1]]
        last = rows[o + n - 1]
        tied = [r for r in rows[o + n:] if r == last]
        if not tied:
            continue
        more = f"{len(tied)}+" if len(rows) == o + n + 50 and len(tied) == 50 else str(len(tied))
        out.append(_fact("tie_cutoff", f"{_sql(order)} {_sql(limit)}",
                         f"{_sql(order).strip()} {_sql(limit).strip()} cuts between equal rows: the last row kept has the "
                         f"ordering value(s) {last}, and {more} more row(s) not kept have exactly the same value(s).",
                         base if base is not None else run(q["db_id"], sql)))
    return out


# ---------------------------------------------------------------- A. changed form of a stored value in the output
_WRAPPERS = (exp.Cast, exp.Lower, exp.Upper, exp.Round, exp.Trim)


def check_value_form(sql: str, q: dict, base=None) -> list:
    tree = parse(sql)
    top = _top_select(tree)
    if top is None:
        return []
    out = []
    for i, e in enumerate(top.expressions):
        inner = e.this if isinstance(e, exp.Alias) else e
        if not isinstance(inner, _WRAPPERS) or not isinstance(inner.this, exp.Column):
            continue                        # only the form of a STORED value (a bare column); ROUND of a computed value is not this case
        target = _sql(inner)

        def unwrap(tr, i=i):
            s = _top_select(tr)
            ex = s.expressions[i]
            node = ex.this if isinstance(ex, exp.Alias) else ex
            node.replace(node.this.copy())
            return True

        new = _variant(sql, unwrap)
        base = base if base is not None else run(q["db_id"], sql)
        alt = run(q["db_id"], new) if new else None
        if alt is None or base is None or same(base, alt):
            continue
        out.append(_fact("value_form", target,
                         f"Output column {i + 1} returns {target}; without the {type(inner).__name__.upper()} it returns the "
                         f"value as computed or stored ({_sql(inner.this)}), and the results differ.",
                         base, new, alt, alt_label=f"output column {i + 1} without {type(inner).__name__.upper()}"))
    return out


# ---------------------------------------------------------------- output columns that are all NULL
def check_null_output(sql: str, q: dict, base=None) -> list:
    """The result has >= 1 row and an output column is NULL in EVERY row. A fact only (no alternative SQL): the decider
    judges whether the question really asks for that value or it is recorded elsewhere. When the output column is a bare
    column, its NULL count in its own table is added."""
    base = base if base is not None else run(q["db_id"], sql)
    if base is None or not base[1]:
        return []
    cols, rows = base
    tree = parse(sql)
    top = _top_select(tree) if tree is not None else None
    info = db_info(q["db_id"])
    out = []
    for k, name in enumerate(cols):
        if any(r[k] is not None for r in rows):
            continue
        extra = ""
        if top is not None and k < len(top.selects):
            e = top.selects[k]
            e = e.this if isinstance(e, exp.Alias) else e
            if isinstance(e, exp.Column):
                r = Scope(top, info).resolve(e)
                if r:
                    table, cname = _real(info, *r)
                    cnt = _blank_counts(q["db_id"], table, cname)
                    total = _row_count(q["db_id"], table)
                    if cnt is not None and total:
                        extra = (f" It is the stored column {table}.{cname}, which is NULL in {cnt['null']} of the "
                                 f"{total} rows of {table}.")
        out.append(_fact("null_output", f"output column {k + 1} ({name})",
                         f"Output column {k + 1} ({name}) is NULL in every one of the {len(rows)} result rows.{extra}",
                         base))
    return out


@lru_cache(maxsize=1024)
def _row_count(db_id: str, table: str):
    conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {_ident(table)}").fetchone()[0]
    except sqlite3.Error:
        return None
    finally:
        conn.close()


CHECKS = {"stored_copy": check_stored_copy, "contained": check_contained, "join_fanout": check_join_fanout,
          "non_key_join": check_non_key_join, "blank_values": check_blank_values, "zero_match": check_zero_match,
          "tie_cutoff": check_tie_cutoff, "value_form": check_value_form, "null_output": check_null_output}


def all_checks(sql: str, q: dict, kinds=KINDS) -> list:
    """Run the checks on one SQL query. A failing query returns []. A check that crashes (unusual SQL) is skipped and reported."""
    base = run(q["db_id"], sql)
    if base is None:
        return []
    out = []
    for k in kinds:
        try:
            out += CHECKS[k](sql, q, base)
        except Exception as e:  # noqa: BLE001
            out.append({"kind": k, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    return out
