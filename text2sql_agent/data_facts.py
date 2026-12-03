"""Data facts: what code can measure about each column, built ONCE per database before any question.

Code only: reads the SQLite files, calls no model, uses no question or gold SQL, never writes to a database.
Writes into schemas/:
  derived_columns.json            stored copies, first detector: a numeric column c with >= 10% non-integer values that
                                  equals a/b, a/b*100 or a*b of two integer columns a, b of the same table in >= 99% of
                                  >= 50 rows (relative tolerance 1e-4). Used for the "stored copy of ..." schema notes.
  derived_columns_for_checks.json stored copies, refined detector used by the edge-case checks (edge_checks.py):
                                  no ">= 10% non-integer" condition; a and b may themselves be stored copies (chains);
                                  b must take >= 2 values on the compared rows; no cycles; two columns computable from
                                  each other are not written (the data cannot tell which one is the copy).
  nested_values.json              text columns with <= 60 distinct values where value A is contained word-wise in
                                  another value B of the same column (e.g. 'Provision 2' in 'Breakfast Provision 2').
  semantic_layer.json             notes attached to schema columns in the SQL-generation prompt.
  semantic_layer_spec.json        notes attached in the specification prompt (spec.py). It is the earlier wording:
                                  the stored-copy note says recomputing gives the exact value, and there is no
                                  separator share. Kept as it was used for the reported results.

    python -m text2sql_agent.data_facts
"""
import collections
import itertools
import json
import re
import sqlite3
import sys

import numpy as np

from .common import DB_ROOT, RICH_SCHEMA_DIR, db_path

OPS = {"a/b": lambda a, b: a / b, "a/b*100": lambda a, b: a / b * 100, "a*b": lambda a, b: a * b}
NESTED_MAX_DISTINCT = 60      # nested values: only columns with at most this many distinct text values
SAMPLE = 5000                 # distinct text values sampled per column for the format notes
SEPARATORS = (",", ";", "|")
SEP_MIN_SHARE = 0.05          # share of distinct values containing a separator to be reported
SEP_MAX_DISTINCT = 5000
NUM = re.compile(r"^-?\d+(\.\d+)?$")
DIGITS = re.compile(r"^\d+$")


def _q(name):
    return '"' + name.replace('"', '""') + '"'


def _tables(conn) -> list[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]


# ---------------------------------------------------------------- stored copies
def numeric_cols(conn, t):
    info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
    return [c[1] for c in info if (c[2] or "").upper() in ("REAL", "INTEGER", "FLOAT", "NUMERIC", "DOUBLE")
            and c[1].lower() != "id" and not c[1].lower().endswith("id")]


def _matrix(conn, t, cols):
    rows = conn.execute(f'SELECT {", ".join(chr(34) + c + chr(34) for c in cols)} FROM "{t}" LIMIT 3000').fetchall()
    return np.array([[np.nan if v is None or isinstance(v, str) else float(v) for v in r] for r in rows])


def derived(conn, t):
    """First detector (schema notes)."""
    cols = numeric_cols(conn, t)
    if not 3 <= len(cols) <= 60:
        return {}
    X = _matrix(conn, t, cols)
    frac = lambda v: np.mean(v[~np.isnan(v)] != np.round(v[~np.isnan(v)])) if np.any(~np.isnan(v)) else 0  # noqa: E731
    out = {}
    for k, c in enumerate(cols):
        y = X[:, k]
        if len(np.unique(y[~np.isnan(y)])) < 10 or frac(y) < 0.10:
            continue
        for (i, a), (j, b) in itertools.permutations(enumerate(cols), 2):
            if k in (i, j) or frac(X[:, i]) > 0.01 or frac(X[:, j]) > 0.01:
                continue
            for name, f in OPS.items():
                with np.errstate(all="ignore"):
                    z = f(X[:, i], X[:, j])
                m = ~np.isnan(y) & np.isfinite(z)
                if m.sum() >= 50 and np.isclose(y[m], z[m], rtol=1e-4, atol=1e-6).mean() >= 0.99:
                    out[c] = {"a": a, "b": b, "op": name}
    return out


def _frac(v):
    v = v[~np.isnan(v)]
    return float(np.mean(v != np.round(v))) if len(v) else 0.0


def derived_for_checks(conn, t):
    """Refined detector (edge-case checks)."""
    cols = numeric_cols(conn, t)
    if not 3 <= len(cols) <= 60:
        return {}
    X = _matrix(conn, t, cols)
    n_unique = [len(np.unique(X[:, k][~np.isnan(X[:, k])])) for k in range(len(cols))]
    out = {}
    for _round in range(2):                       # round 2: a and b may be stored copies found in round 1
        found = dict(out)
        for k, c in enumerate(cols):
            if c in found or n_unique[k] < 10:
                continue
            y = X[:, k]
            for (i, a), (j, b) in itertools.permutations(enumerate(cols), 2):
                if k in (i, j) or n_unique[j] < 2:
                    continue
                if (_frac(X[:, i]) > 0.01 and a not in out) or (_frac(X[:, j]) > 0.01 and b not in out):
                    continue
                if any(p in out and c in (out[p]["a"], out[p]["b"]) for p in (a, b)):
                    continue                      # cycle: a or b is a stored copy computed from c itself
                for name, f in OPS.items():
                    with np.errstate(all="ignore"):
                        z = f(X[:, i], X[:, j])
                    m = ~np.isnan(y) & np.isfinite(z)
                    if len(np.unique(X[m, j])) < 2:
                        continue
                    if m.sum() >= 50 and np.isclose(y[m], z[m], rtol=1e-4, atol=1e-6).mean() >= 0.99:
                        found[c] = {"a": a, "b": b, "op": name}
                        break
                if c in found:
                    break
        if found == out:
            break
        out = found
    mutual = {c for c, r in out.items() for p in (r["a"], r["b"]) if p in out and c in (out[p]["a"], out[p]["b"])}
    for c in sorted(mutual):
        r = out.pop(c)
        print(f"  [computable both ways, not written] {t}.{c} = {r['op']} with a={r['a']}, b={r['b']}")
    return out


# ---------------------------------------------------------------- nested values
def nested(conn, t):
    out = {}
    for _, c, *_ in conn.execute(f'PRAGMA table_info("{t}")').fetchall():
        vals = [r[0] for r in conn.execute(
            f'SELECT DISTINCT "{c}" FROM "{t}" WHERE typeof("{c}")=\'text\' LIMIT {NESTED_MAX_DISTINCT + 1}')]
        if not 2 <= len(vals) <= NESTED_MAX_DISTINCT:
            continue
        sup = {}
        for a in vals:
            if len(a) < 2 or a.isdigit():
                continue
            bs = [b for b in vals if b != a and re.search(r"(^|\W)" + re.escape(a.lower()) + r"($|\W)", b.lower())]
            if bs:
                sup[a] = bs
        if sup:
            out[c] = sup
    return out


# ---------------------------------------------------------------- separators
def separator_columns(conn) -> list[dict]:
    """Text columns where >= 5% of the distinct values contain a separator (first separator that qualifies)."""
    out = []
    for t in _tables(conn):
        for _, col, *_ in conn.execute(f'PRAGMA table_info("{t}")').fetchall():
            vals = [r[0] for r in conn.execute(
                f'SELECT DISTINCT "{col}" FROM "{t}" WHERE typeof("{col}") = \'text\' LIMIT {SEP_MAX_DISTINCT}')]
            if len(vals) < 3:
                continue
            for sep in SEPARATORS:
                with_sep = [v for v in vals if sep in v]
                if len(with_sep) / len(vals) >= SEP_MIN_SHARE:
                    out.append({"table": t, "column": col, "separator": sep,
                                "share": round(len(with_sep) / len(vals), 2), "n_distinct": len(vals),
                                "with_sep": sorted(with_sep, key=len)[:12]})
                    break
    return out


# ---------------------------------------------------------------- column facts
def _shape(v: str) -> str:
    """Shape of a value: digit -> 9, letter -> A, punctuation kept (e.g. '1997-03-12' -> '9999-99-99')."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", v))


DATE_SHAPES = {"9999-99-99": "YYYY-MM-DD", "9999-99-99 99:99:99": "YYYY-MM-DD HH:MM:SS",
               "9999-99-99 99:99:99.9": "YYYY-MM-DD HH:MM:SS.f", "9999/99/99": "YYYY/MM/DD",
               "99:99:99": "HH:MM:SS", "9999-99-99A99:99:99": "YYYY-MM-DDTHH:MM:SS"}


def text_format(vals: list[str]) -> list[str]:
    vals = [v for v in vals if v != ""]
    if len(vals) < 5:
        return []
    out = []
    if all(DIGITS.match(v) for v in vals):
        lens = {len(v) for v in vals}
        lead = [v for v in vals if len(v) > 1 and v.startswith("0")]
        if len(lens) == 1 and lead:
            out.append(f"digit codes stored as text, always {lens.pop()} digits, some with leading zeros "
                       f"(e.g. {lead[0]!r}); a code written without its leading zeros will not match")
        elif lead:
            out.append(f"digit codes stored as text, some with leading zeros (e.g. {lead[0]!r})")
        else:
            out.append("whole numbers stored as text: compare as text or CAST(... AS INTEGER); text order is not numeric order")
        return out
    num = [v for v in vals if NUM.match(v)]
    if any(len(v) > 1 and v.startswith("0") and not v.startswith("0.") for v in num):
        return [f"codes stored as text, some with leading zeros (e.g. {next(v for v in num if v.startswith('0'))!r})"]
    if len(num) == len(vals):
        out.append("numbers stored as text: CAST(... AS REAL) before comparing or sorting numerically")
        return out
    if len(num) >= 0.3 * len(vals):
        other = [v for v in vals if not NUM.match(v)]
        top = [v for v, _ in collections.Counter(other).most_common(4)]
        out.append(f"mixed text: {len(num) / len(vals):.0%} of distinct values are numbers, the rest are words or "
                   f"symbols such as {', '.join(repr(v) for v in top)}; CAST(... AS REAL) before comparing numbers")
        return out
    shapes = collections.Counter(_shape(v) for v in vals)
    common, n = shapes.most_common(1)[0]
    if n >= 0.9 * len(vals) and re.search(r"9", common) and re.search(r"[-/:. ]", common) and len(shapes) <= 3 and common.count("A") <= 1:
        label = DATE_SHAPES.get(common, common.replace("9", "#"))
        ex = next(v for v in vals if _shape(v) == common)
        rest = "" if n == len(vals) else f" ({len(vals) - n} distinct values use another format)"
        out.append(f"stored format {label!r} (e.g. {ex!r}){rest}")
    return out


def column_facts(conn, t: str, info, fks: dict) -> dict:
    facts = {}
    n_rows = conn.execute(f"SELECT COUNT(*) FROM {_q(t)}").fetchone()[0]
    if not n_rows:
        return facts
    for _, c, ctype, *_ in info:
        f = []
        n_null, n_empty, n_text, n_num = conn.execute(
            f"SELECT SUM({_q(c)} IS NULL), SUM(typeof({_q(c)})='text' AND {_q(c)}=''), "
            f"SUM(typeof({_q(c)})='text'), SUM(typeof({_q(c)}) IN ('integer','real')) FROM {_q(t)}").fetchone()
        if n_null and c in fks:     # NULL is noted on foreign keys only (it changes JOIN results); on every column it is noise
            f.append(f"no value (NULL) in {n_null:,} of {n_rows:,} rows; an INNER JOIN to {fks[c]} drops those rows")
        if n_empty:
            f.append(f"empty text '' in {n_empty:,} rows (not NULL)")
        decl = (ctype or "").upper()
        if decl in ("INTEGER", "REAL", "NUMERIC", "FLOAT", "DOUBLE") and n_text and n_text - (n_empty or 0) > 0:
            f.append(f"declared {decl} but {n_text:,} values are stored as text")
        if n_text and (n_text or 0) > (n_num or 0):
            vals = [r[0] for r in conn.execute(
                f"SELECT DISTINCT {_q(c)} FROM {_q(t)} WHERE typeof({_q(c)})='text' LIMIT {SAMPLE}")]
            f += text_format(vals)
        if f:
            facts[c] = f
    return facts


def semantic_layer(conn, d: str, der: dict, nes: dict, for_spec: bool) -> dict:
    db = {}
    for t in _tables(conn):
        info = conn.execute(f"PRAGMA table_info({_q(t)})").fetchall()
        fks = {r[3]: f"{r[2]}.{r[4]}" for r in conn.execute(f"PRAGMA foreign_key_list({_q(t)})").fetchall()}
        for c, f in column_facts(conn, t, info, fks).items():
            db[f"{t}.{c}"] = f
    for t, cols in der.get(d, {}).items():
        for c, r in cols.items():
            form = {"a/b": f"{r['a']} / {r['b']}", "a/b*100": f"{r['a']} / {r['b']} * 100", "a*b": f"{r['a']} * {r['b']}"}[r["op"]]
            if for_spec:
                db.setdefault(f"{t}.{c}", []).append(
                    f"stored copy of {form} with fewer digits; computing 1.0 * {form} from those columns gives the exact value "
                    f"(if the question or evidence gives its own formula, e.g. times 100, follow that formula)")
            else:   # only what the detector measured
                db.setdefault(f"{t}.{c}", []).append(
                    f"stored copy of {form}: equal to {form} within 0.01% in at least 99% of the rows checked")
    for t, cols in nes.get(d, {}).items():
        for c, sup in cols.items():
            pairs = "; ".join(f"{a!r} is contained in {', '.join(repr(b) for b in bs[:4])}" for a, bs in list(sup.items())[:4])
            db.setdefault(f"{t}.{c}", []).append(f"some values contain others: {pairs}")
    if not for_spec:
        for lc in separator_columns(conn):
            checked = f"the first {SEP_MAX_DISTINCT:,}" if lc["n_distinct"] >= SEP_MAX_DISTINCT else f"{lc['n_distinct']:,}"
            ex = ", ".join(repr(v if len(v) <= 50 else v[:50] + "...") for v in lc["with_sep"][:2])
            db.setdefault(f"{lc['table']}.{lc['column']}", []).append(
                f"{lc['share']:.0%} of {checked} distinct text values contain {lc['separator']!r} (e.g. {ex})")
    return db


def _write(name: str, data: dict):
    (RICH_SCHEMA_DIR / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote schemas/{name}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    RICH_SCHEMA_DIR.mkdir(exist_ok=True)
    dbs = sorted(p.name for p in DB_ROOT.iterdir() if p.is_dir())
    der, der_checks, nes = {}, {}, {}
    for d in dbs:
        conn = sqlite3.connect(f"file:{db_path(d).as_posix()}?mode=ro", uri=True)
        for t in _tables(conn):
            for target, fn in ((der, derived), (der_checks, derived_for_checks), (nes, nested)):
                x = fn(conn, t)
                if x:
                    target.setdefault(d, {})[t] = x
        conn.close()
    _write("derived_columns.json", der)
    _write("derived_columns_for_checks.json", der_checks)
    _write("nested_values.json", nes)
    for name, for_spec in (("semantic_layer.json", False), ("semantic_layer_spec.json", True)):
        out = {}
        for d in dbs:
            conn = sqlite3.connect(f"file:{db_path(d).as_posix()}?mode=ro", uri=True)
            out[d] = semantic_layer(conn, d, der, nes, for_spec)
            conn.close()
        _write(name, out)


if __name__ == "__main__":
    main()
