# langgraph-text2sql-agent

A text-to-SQL agent built with [LangGraph](https://github.com/langchain-ai/langgraph) and evaluated on **BIRD Mini-Dev (2026 update, SQLite)**: 500 questions over 11 real-world databases, scored by execution accuracy (EX).

Results on the 320 test questions with DeepSeek-V4.1-Flash (all design work used the other 180 questions):
- **v4 (lean configuration): 82.8% EX (265/320)** vs 70.6% for the official single-call BIRD baseline run with the same model, at about 3.5× its API cost. One specification and one generation strategy, with cost measured from the logged tokens.
- **v3 (full system): 85.9% EX (275/320)** with three strategies and a selection step. Its cost was not logged with cache hits.

The system follows one rule throughout: **code proves, the model decides.**
- Code runs queries on the real data and reports facts ("these two readings give different results", "this join repeats rows").
- A model with thinking decides only where code has shown that a choice changes the answer, and it must quote the sentence of the question that settles it.
- Candidates are eliminated by decided points, never chosen by votes.

## Results

### Test set (320 questions)

| System | EX | Cost per question (peak price) |
|---|---|---|
| Official BIRD baseline, single call, no thinking | 165/320 = 51.6% | $0.0010 |
| Official BIRD baseline, single call, thinking | 226/320 = 70.6% | $0.0050–0.0057 ¹ |
| v4 lean, reasoning off in every step | 229/320 = 71.6% | $0.0057 |
| **v4 lean** (specification + `direct`) | **265/320 = 82.8%** | **$0.0180** |
| **v3 full system** (3 strategies + selection) | **275/320 = 85.9%** | about $0.019–0.049 ² |

- Prices are DeepSeek-V4.1-Flash peak prices per million tokens: $0.006 for cache-hit input, $0.30 for other input, $1.20 for output (thinking included). Off-peak prices are half. Cost = logged tokens × these prices.
- ¹ This run did not log cache hits, so the range goes from "all input hit the cache" to "none did".
- ² From the v3 token counts in [Cost and latency](#cost-and-latency), with the same all-hit / no-hit range.
- **Same conditions per pair.** v4 lean vs the thinking baseline (+12.2 points) and v4 with reasoning off vs the non-thinking baseline (+20.0 points) each compare runs with the same thinking setting.
- **Test-set use.** v3 was frozen on dev and run once on test. The v4 configuration was also chosen on dev only (157/180) and run once on test, but the test set had already been used for v3 and the baselines, so it is not untouched for v4.

#### v3 by strategy

| | EX |
|---|---|
| **Full system** (3 strategies + selection) | **275/320 = 85.9%** |
| `direct` strategy alone | 273/320 = 85.3% |
| `grain` strategy alone | 273/320 = 85.3% |
| `decompose` strategy alone | 270/320 = 84.4% |
| Upper bound: at least one strategy correct | 277/320 = 86.6% |
| All three strategies wrong | 43 |

For reference, the BIRD team reports **61.0%** for the official single-call baseline with the same model on all 500 questions. Our run of that baseline on the 180 dev questions gave 62.8%.

What the numbers say:
- **Selection is no longer the bottleneck.** On 306 of 320 questions, the three strategies return the same result, so no model call is needed. Selection gets 275 of the 277 questions that have a correct candidate.
- **The remaining errors are in generation.** On 43 questions, all three strategies are wrong.

### Development set (180 questions)

Each row adds one component to the row above. Every system was run in full on the same 180 questions. The selection step was run 3 times per system to show its run-to-run noise.

| System | `direct` | `grain` | `decompose` | Upper bound | All 3 wrong | Full system, 3 runs (mean EX) |
|---|---|---|---|---|---|---|
| Official BIRD baseline, single call, no thinking | | | | | | 51.7% |
| Official BIRD baseline, single call, thinking | | | | | | 62.8% |
| Agent: 3 strategies + checks + selection | 135 | 134 | 134 | 151 | 29 | 149 / 149 / 147 (82.4%) |
| + join fan-out check during generation | 137 | 139 | 142 | 151 | 29 | 150 / 151 / 147 (83.0%) |
| + specification written before SQL, given to all strategies | 157 | 156 | 157 | 160 | 20 | **158 / 158 / 158 (87.8%)** |
| + NULL / blank checks, one wording rule (final system) | 162 | 159 | 162 | 163 | 17 | **162 / 161 / 161 (89.6%)** |

- **The specification is the largest single gain.** A separate 46-question test isolated it:
  - It used 23 questions where all three strategies were wrong in an earlier run, plus 23 control questions where all three were right.
  - Re-run without the specification, 17 of the 23 were still all wrong. With it, 7 were.
  - It broke 1 of the 23 control questions.
- **The last row is partly noise.** About +2 / −1 questions can be traced to the new checks. The rest comes from the specification reading some questions differently when it is rebuilt. The true level of the final system on dev is about 158–162.
- **Selection measured alone**, on the same fixed candidates from an earlier generation step:

  | Selector | 3 runs |
  |---|---|
  | CHESS-style unit tests, with tie-breaks | 145 / 142 / 144 |
  | This system's elimination | 153 / 152 / 151 |

  The questions where candidates disagreed were also used to design the checks, so this gain may be optimistic.

**v4 lean on dev:** 157/180 = 87.2% at $0.0166 per question (specification with `--lean-spec --checks-v2 --follow-given`, then the `direct` strategy only, no selection).

Both test scores are below dev: v3 85.9% vs 89.6%, v4 82.8% vs 87.2%. This is expected when every design choice was made on dev.

## How it works

```
                         question + evidence
                                 |
                 [1] specification (thinking, no SQL seen)
                                 |
        +------------------------+------------------------+
        |                        |                        |
 [2] agent: direct        [2] agent: grain        [2] agent: decompose
   tool: run_sql            tool: run_sql            tool: run_sql
   checks on final SQL      checks on final SQL      checks on final SQL
        |                        |                        |
        +------------------------+------------------------+
                                 |
               [3] selection: group by result, find what differs,
                   decide from the question, eliminate
                                 |
                             final SQL
```

### [0] Data preparation (code only, once per database)

These steps read only the databases. They see no question and call no model.

- **Enriched schema:**
  - types, keys, column descriptions and value meanings from BIRD's description files;
  - all stored values for columns with at most 10 distinct values, otherwise the 3 most frequent.
- **Data facts per column:**
  - codes stored as text with leading zeros;
  - numbers stored as text;
  - date formats;
  - NULLs in foreign keys (an INNER JOIN drops those rows);
  - empty strings;
  - values contained in other values (`'Oak'` inside `'Red Oak'`);
  - share of values containing a separator (a possible list in one cell);
  - **stored copies**: columns equal to `a / b`, `a / b * 100` or `a * b` of two other columns on at least 99% of rows. Chance matches and cycles are filtered out.

### [1] Specification: read the question before any SQL

One thinking-mode call per question, with `run_sql` to look at the data. The specification is written before any SQL exists, so it cannot describe a candidate after the fact.

It records:
- **the answer shape:** columns, one row or many, order;
- **a list of decisions:** column choice, filters, counting unit, calculation, matching, joins, output form. Each decision has:
  - a short SQL fragment;
  - the quoted source sentence and its rank;
  - whether it is *settled* or *open*.

It must also answer five self-checks:
1. Output columns and their order.
2. The counting unit after the joins.
3. The scope of each filter.
4. What each ratio divides by what.
5. The direction of each comparison, and whether the question means "only" or "at least".

Code then checks the specification:
- quotes appear verbatim in the question or evidence;
- the columns exist;
- filter values occur in the data;
- settled filters have a source sentence.

Errors go back to the model once. Anything still wrong is kept as a flag.

The same specification goes into the prompt of all three strategies, and the selection step reuses it.

### [2] Generation: three agents with different reasoning strategies

Each strategy is a LangGraph agent: `prepare_prompt → agent ⇄ tools → check_final_sql → submit`.

**The prompt** is the official BIRD template plus:
- the enriched schema with data facts;
- rules for reading the question (which kind of sentence decides what);
- a generic checklist of SQL pitfalls, with no table or column names;
- the specification.

**The tool** is a read-only `run_sql`: 20 rows, 10 s timeout, at most 8 calls. The agent runs in non-thinking mode.

| Strategy | What the agent writes before the SQL |
|---|---|
| `direct` | Nothing extra |
| `grain` | One line on the grain: what one answer row is, what is counted and at which unit, whether one stored row is exactly one unit |
| `decompose` | Sub-questions with SQL drafts, checked with `run_sql`, then combined (after CHASE-SQL's divide-and-conquer generator) |

**Checks on the final SQL.** At most 3 revision rounds. Each check runs on the real data and stays silent when it finds nothing.

| Check | What code proves | What happens |
|---|---|---|
| Execution | The SQL fails, or there is no SQL | The agent revises |
| Absent value | A filter value does not occur in the column | The agent revises |
| Stored copy | Recomputing a stored-copy column from its parts changes the result | The decider is asked. Code recomputes by default; it keeps the stored value only if the decider quotes a sentence asking for it |
| Contained value | Matching `'Oak'` exactly and also matching `'Red Oak'` give different results | The decider is asked. If it chooses the wider match, code rewrites the SQL |
| Join fan-out | A join repeats the rows being counted, summed or averaged | The decider is asked. If each row must count once, the agent rewrites |
| All-NULL output | An output column is NULL in every result row | The decider is asked. If the value is recorded elsewhere, the agent rewrites |
| NULL vs blank | The SQL treats only NULL, or only `''`, as "no value", and treating both changes the result | The decider is asked. If both mean "no value", code applies the change |
| Code format | A code literal is missing its leading zeros | Code pads it |

**The decider** is one shared prompt, in thinking mode.
- **Input:** the question, the reading rules, and for each point the options with their SQL and their results on the data.
- **Output:** for each point, the options that do what the question asks, plus the sentence of the question or evidence that settles it, copied verbatim.
- **Quote check:** code checks the quote. A point without a valid quote counts as undecided, and the default applies.

### v4: the lean configuration

v4 reuses the components above with opt-in flags on `spec.py` (all off by default, so v3 runs reproduce unchanged), and runs only the `direct` strategy, so there is no selection step.

- **`--lean-spec`:** a shorter specification format, at most two rounds of `run_sql` calls, and when a check fails the model repairs only the failing items instead of rewriting the whole specification.
- **`--checks-v2`:** keeps the quote check (quotes appear verbatim in the question or evidence), fixes the column and value checks that raised false alarms (aliases, expressions, `rowid`, `IN` lists, comparisons), and drops the rank checks, which were found to be false alarms on the dev logs.
- **`--follow-given`:** column descriptions and value meanings from the schema count as given information, like the question and evidence. Each decision is either *settled* or a *guess* (there are no open decisions), and the SQL step follows the guesses.

Before these changes, about 84% of the cost of specification + `direct` was the specification, most of it the model's output.

### [3] Selection: what differs, why, and what the question says

1. **Group.** Run the three candidates and group them by result set, compared as the BIRD scorer compares them.
   - If there is one group, it is the answer. This happens on about 96% of questions and needs no model call.
2. **Type-only differences.** If two groups differ only in type, and one returns a stored column as stored while the other `CAST`s that same column, the cast group is dropped. Code traces each output column to its source with sqlglot lineage, through CTEs.
3. **Find what differs.** Code lists:
   - differences in the result: column count, row count, rows found in only one group;
   - differences in the SQL: WHERE conditions, DISTINCT, LIMIT, join type, column order;
   - the facts from every check, run on each group;
   - the result shape compared with the specification.
4. **Find the cause.** Code builds variants that change one difference at a time. A difference becomes a decision point only if removing it turns one group's result into another group's result. Other differences are shown as information, never as reasons to eliminate.
5. **Decide.** The decider sees all points in one call, with the specification.
6. **Eliminate.** Groups that are wrong on a decided point are removed.
   - If more than one group survives, the decider's guess is used and recorded as a guess.
   - There is no scoring and no voting.

## Design principles

- **No benchmark-specific content.** No BIRD table, column, value or question appears in any hand-written prompt, rule or check. Examples in prompts come from domains outside the 11 databases.
- **No rules fitted to errors just seen.** A rule must follow from the words of the question, or from a fact code can verify on the data. Otherwise the point stays open and is reported. Before adding a rule, counterexamples are searched for on questions that were not used to write it.
- **No voting.** Selection eliminates candidates. It never counts them.
- **Thinking only where a judgement decides the answer:** in the specification and the decider. The tool-calling agent runs without thinking.
- **Gold SQL is never seen by the system.** Only the scorer uses it.
- **Honest measurement.**
  - A change is kept only if its effect can be explained, not because the score went up.
  - Every regression is traced by running both the gold and the predicted SQL.
  - Run-to-run noise is reported with every comparison.

## Cost and latency

Averages per question on the 320-question test run (DeepSeek-V4.1-Flash):

| Step | Input tokens | Output tokens | Time |
|---|---|---|---|
| Specification (thinking) | 33.3k | 11.9k | about 1 min (43 min for 320 questions on 8 workers) |
| Generation, 3 strategies | 67.8k | 2.0k | median 4–5 s per strategy, p90 15–17 s |
| Decider during generation (asked on 7–8% of runs) | 0.3k | 0.6k | included above |
| Selection (model called on 13 of 320 questions) | 0.1k | 0.1k | about 22 s per call |
| **Total** | **≈ 102k** | **≈ 15k** | **about 1–1.5 min**, mostly the specification |

The three strategies are independent and can run in parallel.

**v4 lean** on the same 320 questions: **$0.0180 per question** at peak price, computed from the logged tokens with cache hits. The whole run cost $2.87 at off-peak price. With reasoning off in every step, the cost is $0.0057 per question ($0.0041 specification, $0.0016 generation and decider).

## Limitations

- **One model.** All numbers are for DeepSeek-V4.1-Flash. No other model was tested with this system.
- **The specification varies between builds.** Rebuilding it changes how a few questions are read. On dev, two full runs of the same system gave 158 and 162. This is now the main source of noise.
- **Generation sets the ceiling.** 43 of 320 test questions have no correct candidate, and selection cannot recover them.
- **Known disagreements with gold, accepted rather than patched:**
  - "Return a stored value as stored" can disagree with a gold query that casts it.
  - Recomputing a stored copy can differ from gold in the last floating-point digit.
- **Difficulty labels.** In the 2026 SQLite file, 460 of 500 questions are labelled `challenging`, far from the original Mini-Dev split. Per-difficulty scores are not reported.
- **Two versions of some data facts, kept as they were run.**
  - The specification prompt uses an earlier wording of the data facts: its stored-copy note says recomputing gives the exact value, and it has no separator share. The generation prompt uses the later wording.
  - The schema notes use the first stored-copy detector, while the data checks use a refined one.
  - Both are kept so the code reproduces the reported numbers (`schemas/semantic_layer_spec.json`, `derived_columns.json`).
- **BIRD-shaped input.** The system expects a question with optional evidence, and a database prepared by the step-0 scripts.
- **Scorer.** Scores come from this repository's scorer, which compares result sets like BIRD's `evaluation_ex.py`, with a 30 s timeout.

## History

| Version | What it did | Dev EX |
|---|---|---|
| v1 | One agent run with an enriched schema and an execution check | 77–80% |
| v2 | Three strategies and CHESS-style unit-test selection | 86.1% |
| v3 (default) | Elimination by decided points instead of voting, plus the specification, the data checks and the decider | 89.6% |
| v4 (lean, opt-in flags) | Shorter specification with fewer, corrected checks, settled/guess decisions, one strategy, no selection; cost measured with cache hits | 87.2% |

- v2 broke ties by votes and by strategy order, and its candidate pool was chosen on the same dev set.
- These versions differ in many ways at once, so their dev scores are not one-factor comparisons.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env                           # add DEEPSEEK_API_KEY
python -m text2sql_agent.download_data         # BIRD Mini-Dev SQLite (~800 MB)

# [0] data preparation: reads the databases only, no model calls
python -m text2sql_agent.build_schema          # enriched schemas -> schemas/<db>.txt
python -m text2sql_agent.data_facts            # stored copies, contained values, data facts -> schemas/*.json
```

## Usage

```bash
IDS=@splits/dev_ids.txt                        # or a comma-separated list: 0,1,2
SPEC=runs/spec_dev__deepseek-flash

# [1] specification, one per question (thinking)
python -m text2sql_agent.spec --ids "$IDS" --out "$SPEC" --workers 8

# [2] three strategies (SQL generation without thinking; the decider thinks)
for s in direct grain decompose; do
  python -m text2sql_agent.run --mode agent --strategy $s --ids "$IDS" --spec-from "$SPEC" --workers 4
done

# [3] selection
python -m text2sql_agent.selection agent_direct_spec__deepseek-flash agent_grain_spec__deepseek-flash     agent_decompose_spec__deepseek-flash --spec-from "$SPEC" --out runs/selection_dev__deepseek-flash --workers 4

# score
python -m text2sql_agent.evaluate runs/selection_dev__deepseek-flash
```

v4 lean configuration:

```bash
SPEC=runs/spec_lean_dev__deepseek-flash
python -m text2sql_agent.spec --ids "$IDS" --out "$SPEC" --workers 8 --lean-spec --checks-v2 --follow-given
python -m text2sql_agent.run --mode agent --strategy direct --ids "$IDS" --spec-from "$SPEC" --workers 4 --tag _lean
python -m text2sql_agent.evaluate runs/agent_direct_spec_lean__deepseek-flash

# reasoning off in every step: add --no-thinking to spec.py and --decide-no-thinking to run.py
```

- **Splits.** `splits/dev_ids.txt` holds the 180 development questions and `splits/test_ids.txt` the 320 held-out ones.
- **Resumable.** Every step writes each question as soon as it finishes. On an API error (for example, out of credit) it stops cleanly with exit code 1, and re-running the same command continues with the missing questions.
- **Traces.** Every model call, check, decision (with its thinking) and rewrite is saved in `traces.jsonl`.
- **Ablations.** `run.py --no-fanout`, `--no-null-checks`, `--decide-no-thinking`, or no `--spec-from`; `spec.py --no-thinking`. `spec.py --decide-once` and `--decision-lock` are experimental variants that did not beat v4 on dev.
- **Baseline.** `python -m text2sql_agent.run --mode baseline --ids "$IDS" [--thinking]` (official BIRD prompt, one call).
- **No-API replay.** `run.py --replay runs/<run>` replays recorded model replies with a fixed decider, and `selection.py --fake-decider A` uses a fixed decider, to test the code paths without any API call.

## Repository layout

```
text2sql_agent/
  common.py          paths, limits, safe read-only SQL execution with timeout, model setup, call trace
  build_schema.py    enriched schema
  data_facts.py      [0] data facts per column: stored copies, contained values, formats (code only)
  reading_rules.py   rules for reading the question (which sentence decides what)
  spec.py            [1] specification, with code checks on quotes, columns and values (v4 flags included)
  decision_lock.py   experimental: writes the specification in four group calls and locks settled decisions (--decision-lock)
  agent.py           [2] LangGraph agent, the three strategies, checks and settling of the final SQL
  final_checks.py    checks asked back to the agent (absent value, NULL join keys, Reading) and code padding
  edge_checks.py     the data checks (stored copy, contained value, fan-out, NULL/blank, ...)
  decide.py          the shared decider (thinking), with a verbatim quote check
  selection.py       [3] selection by elimination
  sql_tree.py        SQL parsing helpers (sqlglot): keys, scopes, alias resolution
  run.py             batch runner (parallel, resumable, per-question writes)
  replay.py          fake models for no-API runs
  evaluate.py        EX scoring (set equality of result rows, as in BIRD's evaluation_ex.py)
  baseline.py        official BIRD single-call baseline
splits/              dev (180) and test (320) question ids
```

## References and data

- **BIRD:** Li et al., *Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs*, NeurIPS 2023.
  - Mini-Dev data: [birdsql/bird_mini_dev](https://huggingface.co/datasets/birdsql/bird_mini_dev), CC BY-SA 4.0. The data is not included in this repository.
- **CHESS:** Talaei et al., *CHESS: Contextual Harnessing for Efficient SQL Synthesis*, 2024.
  - It informed the database exploration and the execution-based revision.
  - Its unit-test selector was the starting point that the elimination selector replaced.
- **CHASE-SQL:** Pourreza et al., *CHASE-SQL: Multi-Path Reasoning and Preference Optimized Candidate Selection in Text-to-SQL*, 2024. It informed the multi-strategy generation (`decompose`).

## License

MIT
