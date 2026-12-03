"""Reading SQL with sqlglot: database keys and columns, SELECT scopes, alias resolution.

Used by the edge-case checks, the final-SQL checks and the selection step. Code only, no model calls.
"""
import itertools
import sqlite3
from collections import defaultdict
from functools import lru_cache

import sqlglot
from sqlglot import exp

from .common import db_path

DIALECT = "sqlite"


class DBInfo:
    """Tables, columns, primary keys and foreign keys read from the SQLite file itself (lower-case names for comparison)."""

    def __init__(self, db_id: str):
        conn = sqlite3.connect(f"file:{db_path(db_id).as_posix()}?mode=ro", uri=True)
        self.tables = {}            # lower name -> original name
        self.columns = {}           # lower table -> {lower column: original name}
        self.pk = {}                # lower table -> [lower columns]
        fks = []                    # ((table, column), (target table, target column))
        for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            tl = t.lower()
            self.tables[tl] = t
            info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
            self.columns[tl] = {c[1].lower(): c[1] for c in info}
            self.pk[tl] = [c[1].lower() for c in sorted(info, key=lambda c: c[5]) if c[5]]
            for row in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
                ref_t, from_c, to_c = row[2].lower(), row[3].lower(), row[4]
                fks.append(((tl, from_c), (ref_t, to_c)))
        conn.close()
        # A foreign key without a target column points to the target table's primary key.
        fixed = []
        for (a, (rt, rc)) in fks:
            if rc is None and len(self.pk.get(rt, [])) == 1:
                rc = self.pk[rt][0]
            if rc is not None and rt in self.tables:
                fixed.append((a, (rt, rc.lower())))
        # Joinable column pairs: foreign key -> primary key, and implied pairs (two columns pointing to the same key).
        self.join_pairs = set()
        refs = defaultdict(list)
        for a, b in fixed:
            self.join_pairs.add(frozenset((a, b)))
            refs[b].append(a)
        for target, srcs in refs.items():
            for x, y in itertools.combinations(srcs, 2):
                self.join_pairs.add(frozenset((x, y)))
        # Table-level join graph.
        self.graph = defaultdict(set)
        for pair in self.join_pairs:
            if len(pair) < 2:
                continue            # a foreign key pointing to itself
            (t1, _), (t2, _) = tuple(pair)
            if t1 != t2:
                self.graph[t1].add(t2)
                self.graph[t2].add(t1)

    def has_column(self, table: str, col: str) -> bool:
        return col.lower() in self.columns.get(table.lower(), {})


@lru_cache(maxsize=None)
def db_info(db_id: str) -> DBInfo:
    return DBInfo(db_id)


# ---------------------------------------------------------------- reading SQL one SELECT at a time
def own_nodes(select: exp.Expression):
    """Nodes that belong to this SELECT only, without entering nested subqueries."""
    return select.walk(prune=lambda n: n is not select and isinstance(n, (exp.Select, exp.Subquery)))


class Scope:
    """One SELECT: which tables (alias -> real table) and which column belongs to which table."""

    def __init__(self, select: exp.Select, info: DBInfo):
        self.select, self.info = select, info
        self.alias = {}             # lower alias -> lower real table (None for a derived table / CTE)
        self.instances = []         # real tables in order of appearance (a repeated table appears twice)
        sources = []
        frm = select.args.get("from_") or select.args.get("from")   # sqlglot 30 names the key "from_"
        if frm:
            sources.append(frm.this)
        sources += [j.this for j in select.args.get("joins") or []]
        for s in sources:
            if isinstance(s, exp.Table) and s.name.lower() in info.tables:
                al = (s.alias_or_name or s.name).lower()
                self.alias[al] = s.name.lower()
                self.instances.append(s.name.lower())
            else:
                self.alias[(s.alias_or_name or "").lower()] = None
        self.has_derived = any(v is None for v in self.alias.values())

    def resolve(self, col: exp.Column):
        """(real table, column) of a column; None when it cannot be resolved (derived table, ambiguous, outer column)."""
        name = col.name.lower()
        if col.table:
            t = self.alias.get(col.table.lower())
            return (t, name) if t and self.info.has_column(t, name) else None
        owners = [t for t in set(self.alias.values()) if t and self.info.has_column(t, name)]
        return (owners[0], name) if len(owners) == 1 else None


def parse(sql: str):
    try:
        return sqlglot.parse_one(sql, read=DIALECT)
    except Exception:  # noqa: BLE001
        return None


def selects(tree) -> list[exp.Select]:
    return list(tree.find_all(exp.Select)) if tree is not None else []


def in_join_on(node) -> bool:
    p = node.parent
    while p is not None and not isinstance(p, exp.Select):
        if isinstance(p, exp.Join):
            return True
        p = p.parent
    return False
