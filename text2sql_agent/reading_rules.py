"""Reading rules shared by every model step: SQL generation, the specification, and the decider.

Plain wording; the examples do not come from any BIRD database. They say how to rank the sources that speak about
the same idea (question, evidence, schema), how to use the data facts of the semantic layer, and how to read two
phrasings ("for every X", "N decimal places") whose meaning follows from the words themselves.
"""

# Ranks of the sources. A schema description is never rank 1: it explains stored values, it is not a formula.
RANKS = """Sources, from strongest to weakest:
1. An explicit requirement in the question ("only count ...", "do not include ...", "exactly as it appears", "for each X, even with none") or an explicit formula in the question or evidence. Always follow it.
2. A term of the question that names a column or a stored value: it tells you WHICH column or value to use. How to use the values (as stored or computed, exact or partial match, number or text format) is decided by rank 1 and by the data facts, not by the name.
3. An evidence sentence that explains what a term means, or notes one case. It explains the term; it does not replace a value the question names, and it does not add or remove filters unless it states in its own words that something is added to or left out of what the question asks.
4. A phrase that only describes the context or the data set as a whole (for example "for the members of the reading circle we study"). Never a filter.
A column description or "value meaning" in the schema is not a source of rank 1: it explains what the stored values are (for example "total = a x b" means the column already holds the total), it is not a formula to compute."""

# --follow-given (2026-12-09, user decision): a schema description is given by the task like the question and the
# evidence and stands with them; which source is stronger depends only on how specific its meaning is. The last
# sentence of RANKS (written by Claude on 2026-11-29, not the user's) is replaced.
_RANKS_SCHEMA = ('\nA column description or "value meaning" in the schema is not a source of rank 1: it explains what '
                 'the stored values are (for example "total = a x b" means the column already holds the total), it is '
                 'not a formula to compute.')
assert RANKS.count(_RANKS_SCHEMA) == 1
RANKS_GIVEN = RANKS.replace(_RANKS_SCHEMA, '\nA column description or "value meaning" in the schema is given by the task, '
                            'like the question and the evidence: rank it by what it says, as you would the same words in '
                            'the question or evidence (the more specific meaning is the stronger one).')

# How to use the data facts the semantic layer attaches to columns. Stored copies are recomputed from their parts
# unless the question or evidence explicitly asks for the stored value; other stored values are returned as stored.
DATA_RULES = """Data facts (in the schema, after "data facts:"):
- A column marked "stored copy of ..." is computed from its parts, unless the question or evidence explicitly asks for the value as stored (then keep it) or gives its own formula (then follow that formula).
- Any other stored value the question asks for is returned as stored, unless the question or evidence asks for another form.
- A value contained in other stored values (for example 'Oak' inside 'Red Oak'): decide from the question whether the other values count; look at them with run_sql.
- Many values containing a separator (for example 'A, B'): decide from the question whether a cell is one value or a list of items; look at the values with run_sql.
- Codes with leading zeros, numbers stored as text, date formats: write literals in the stored format.
- A foreign key with NULL values: an INNER JOIN drops those rows; when the question excludes something ("not X"), decide whether rows with no linked value count."""

# --follow-given (2026-12-09, user decision): a schema description stands with the question and the evidence, so the
# rules that name the question (or the question or evidence) as what decides name schema descriptions too.
_DATA_GIVEN_REPLACE = [
    ("unless the question or evidence explicitly asks for the value as stored",
     "unless the question, the evidence or a schema description explicitly asks for the value as stored"),
    ("unless the question or evidence asks for another form.",
     "unless the question, the evidence or a schema description asks for another form."),
    ("decide from the question whether the other values count",
     "decide from what the question, the evidence and the schema descriptions say whether the other values count"),
    ("decide from the question whether a cell is one value or a list of items",
     "decide from what the question, the evidence and the schema descriptions say whether a cell is one value or a "
     "list of items"),
]
DATA_RULES_GIVEN = DATA_RULES
for _old, _new in _DATA_GIVEN_REPLACE:
    assert DATA_RULES_GIVEN.count(_old) == 1, _old
    DATA_RULES_GIVEN = DATA_RULES_GIVEN.replace(_old, _new)

# Two phrasings read from their words (checked for counter-examples on the 180 dev questions before adoption).
WORDS = """Words of the question:
- "For every X" or "every X": all X that meet the question's other conditions, including X with no matching rows in the other tables used for the answer (keep them in the answer), unless the question says otherwise.
- "Rounded to N decimal places" or "to N decimals": round the number with ROUND(value, N) and return it as a number, not as formatted text, unless the question asks for a text form."""

# --follow-given: what may say otherwise is the question, the evidence or a schema description.
_WORDS_GIVEN_REPLACE = [
    ("unless the question says otherwise.", "unless the question, the evidence or a schema description says otherwise."),
    ("unless the question asks for a text form.",
     "unless the question, the evidence or a schema description asks for a text form."),
]
WORDS_GIVEN = WORDS
for _old, _new in _WORDS_GIVEN_REPLACE:
    assert WORDS_GIVEN.count(_old) == 1, _old
    WORDS_GIVEN = WORDS_GIVEN.replace(_old, _new)
