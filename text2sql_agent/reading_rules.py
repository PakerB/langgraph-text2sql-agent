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

# How to use the data facts the semantic layer attaches to columns. Stored copies are recomputed from their parts
# unless the question or evidence explicitly asks for the stored value; other stored values are returned as stored.
DATA_RULES = """Data facts (in the schema, after "data facts:"):
- A column marked "stored copy of ..." is computed from its parts, unless the question or evidence explicitly asks for the value as stored (then keep it) or gives its own formula (then follow that formula).
- Any other stored value the question asks for is returned as stored, unless the question or evidence asks for another form.
- A value contained in other stored values (for example 'Oak' inside 'Red Oak'): decide from the question whether the other values count; look at them with run_sql.
- Many values containing a separator (for example 'A, B'): decide from the question whether a cell is one value or a list of items; look at the values with run_sql.
- Codes with leading zeros, numbers stored as text, date formats: write literals in the stored format.
- A foreign key with NULL values: an INNER JOIN drops those rows; when the question excludes something ("not X"), decide whether rows with no linked value count."""

# Two phrasings read from their words (checked for counter-examples on the 180 dev questions before adoption).
WORDS = """Words of the question:
- "For every X" or "every X": all X that meet the question's other conditions, including X with no matching rows in the other tables used for the answer (keep them in the answer), unless the question says otherwise.
- "Rounded to N decimal places" or "to N decimals": round the number with ROUND(value, N) and return it as a number, not as formatted text, unless the question asks for a text form."""
