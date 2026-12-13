"""Run the baseline or one generation strategy of the agent on a set of questions, with resumable output.

Examples:
    python -m text2sql_agent.run --mode baseline --ids @splits/dev_ids.txt
    python -m text2sql_agent.run --mode agent --strategy grain --ids @splits/dev_ids.txt \
        --spec-from runs/spec_dev__deepseek-flash --workers 4

Output: runs/<variant>__<model>/predictions.jsonl (one line per question) and traces.jsonl (full message history and
every check). Each question is written as soon as it is done; questions already in predictions.jsonl are skipped, so
re-running the same command after a stop continues where it left off. An unrecoverable API error (402, repeated 429 or
5xx) stops the run with exit code 1. Questions run in db_id order so consecutive calls share the cached schema prefix.
"""
import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage

from .common import DEFAULT_MODEL, RUNS_DIR, cached_input_tokens, load_questions, make_llm
from .spec import parse_ids


def pick_questions(n: int | None, seed: int, exclude_n: int | None = None, exclude_seed: int = 0) -> list[dict]:
    """n random questions (fixed seed). exclude_n removes the sample (exclude_n, exclude_seed) first,
    which keeps two samples disjoint."""
    qs = load_questions()
    if exclude_n:
        dev = {q["question_id"] for q in random.Random(exclude_seed).sample(qs, exclude_n)}
        qs = [q for q in qs if q["question_id"] not in dev]
    if n is not None:
        qs = random.Random(seed).sample(qs, n)
    return sorted(qs, key=lambda q: (q["db_id"], q["question_id"]))


def usage_of(messages) -> dict:
    calls = [m for m in messages if isinstance(m, AIMessage)]
    inp = sum((m.usage_metadata or {}).get("input_tokens", 0) for m in calls)
    out = sum((m.usage_metadata or {}).get("output_tokens", 0) for m in calls)
    cached = sum(cached_input_tokens(m) or 0 for m in calls)
    return {"model_calls": len(calls), "input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out}


def dump_messages(messages) -> list[dict]:
    out = []
    for m in messages:
        d = {"role": m.type, "content": m.content}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = [{"name": t["name"], "args": t["args"]} for t in m.tool_calls]
        if isinstance(m, AIMessage):
            if m.usage_metadata:
                d["usage"] = {k: m.usage_metadata.get(k) for k in ("input_tokens", "output_tokens")}
                d["usage"]["cached_input_tokens"] = cached_input_tokens(m)
            r = (m.additional_kwargs or {}).get("reasoning_content")
            if r:
                d["reasoning"] = r
        out.append(d)
    return out


def error_kind(e: Exception) -> str:
    """'402' (out of credit), '429' (rate limit), 'busy' (transient: 5xx, timeout, network), or 'other'."""
    code = None
    for attr in ("code", "status_code"):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            code = v
    text = f"{type(e).__name__} {e}"
    if code == 402 or "402" in text or "Insufficient Balance" in text:
        return "402"
    if code == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "429"
    if (code and 500 <= code < 600) or any(s in text for s in ("503", "500", "UNAVAILABLE", "Timeout", "timed out", "Connection")):
        return "busy"
    return "other"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "agent"], required=True)
    ap.add_argument("--strategy", choices=["direct", "grain", "decompose"], help="agent: generation strategy")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int, help="number of random questions")
    g.add_argument("--all", action="store_true", help="all 500 questions")
    g.add_argument("--ids", help="question_ids: '1,2,3' or @file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-n", type=int, help="remove the random sample of this size first")
    ap.add_argument("--exclude-seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the output folder name")
    ap.add_argument("--workers", type=int, default=1, help="questions run in parallel (Gemini free tier: keep 1)")
    ap.add_argument("--thinking", action="store_true", help="baseline only: DeepSeek thinking mode")
    ap.add_argument("--spec-from", help="agent: folder with specs.jsonl (spec.py); the specification is added to the prompt")
    ap.add_argument("--no-fanout", action="store_true", help="agent ablation: switch off the join fan-out check")
    ap.add_argument("--no-null-checks", action="store_true",
                    help="agent ablation: switch off the all-NULL output check and the half-handled NULL/blank check")
    ap.add_argument("--decide-no-thinking", action="store_true",
                    help="2026-12-09 ablation (user asked for the full system with thinking off everywhere): the decider "
                         "of the generation checks runs without thinking (default: thinking)")
    ap.add_argument("--replay", help="NO API CALLS: replay the AI replies recorded in <run dir>/traces.jsonl "
                                     "(replay.ReplayLLM) with a fixed decider, to test the code paths")
    args = ap.parse_args()
    if args.mode == "agent" and not args.strategy:
        raise SystemExit("--mode agent needs --strategy direct|grain|decompose.")
    if args.mode == "baseline" and (args.strategy or args.spec_from or args.no_fanout or args.no_null_checks
                                    or args.decide_no_thinking):
        raise SystemExit("--strategy, --spec-from, --no-fanout, --no-null-checks are agent options.")
    if args.mode == "agent" and args.thinking:
        raise SystemExit("--thinking is a baseline option: SQL generation runs without thinking.")

    if args.mode == "baseline":
        name = "baseline" + ("_thinking" if args.thinking else "")
    else:
        name = (f"agent_{args.strategy}" + ("_spec" if args.spec_from else "") + ("_nofanout" if args.no_fanout else "")
                + ("_nonullchecks" if args.no_null_checks else ""))
    name += args.tag + ("_replay" if args.replay else "")
    out_dir = RUNS_DIR / f"{name}__{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file, trace_file = out_dir / "predictions.jsonl", out_dir / "traces.jsonl"
    done = set()
    if pred_file.exists():
        done = {json.loads(l)["question_id"] for l in pred_file.read_text(encoding="utf-8").splitlines() if l.strip()}

    if args.ids:
        want = set(parse_ids(args.ids))
        sample = sorted((q for q in load_questions() if q["question_id"] in want), key=lambda q: (q["db_id"], q["question_id"]))
    else:
        sample = pick_questions(None if args.all else args.n, args.seed, args.exclude_n, args.exclude_seed)
    if args.replay:
        # Replay only the questions of the recorded run: never build a prompt for any other question.
        have = {json.loads(l)["question_id"] for l in (Path(args.replay) / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        sample = [q for q in sample if q["question_id"] in have]
    questions = [q for q in sample if q["question_id"] not in done]
    if args.spec_from:
        # One specification per question, shared by the three strategies. Stop before any API call if one is missing.
        from . import spec as spec_mod
        specs = spec_mod.load_specs(args.spec_from)
        missing = [q["question_id"] for q in questions if not (specs.get(q["question_id"]) or {}).get("spec")]
        if missing:
            raise SystemExit(f"--spec-from: no specification for questions {missing}; build them with spec.py first.")
        questions = [{**q, "_spec_block": spec_mod.generation_block(specs[q["question_id"]]["spec"],
                                                                     specs[q["question_id"]]["flags"],
                                                                     lean=specs[q["question_id"]].get("lean", False),
                                                                     given=specs[q["question_id"]].get("given", False)),
                      # --follow-given record: the SQL step and its decider read with the same rules as the spec
                      **({"_follow_given": True} if specs[q["question_id"]].get("given") else {})}
                     for q in questions]
    print(f"{name} / {args.model}: {len(sample)} questions, {len(questions)} not run yet.")

    if args.replay:
        from .replay import FixedDecider, ReplayLLM
        llm, decide_llm = ReplayLLM.from_run(args.replay), FixedDecider()
    else:
        llm = make_llm(args.model, thinking=args.thinking)
        decide_llm = make_llm(args.model, thinking=not args.decide_no_thinking) if args.mode == "agent" else None
    if args.mode == "agent":
        from . import agent
        graph = agent.make_graph(llm, args.strategy, decide_llm, fanout=not args.no_fanout,
                                 null_checks=not args.no_null_checks)
        solve = lambda q: agent.solve(graph, q)          # noqa: E731
    else:
        from . import baseline
        solve = lambda q: baseline.solve(llm, q)          # noqa: E731

    stop = threading.Event()      # set on out-of-credit / persistent errors: questions not started are skipped
    write_lock = threading.Lock()
    done_count = [0]

    def solve_with_retry(q):
        """Solve one question, waiting and retrying on transient errors. Returns None if the run must stop."""
        if stop.is_set():
            return None
        t0 = time.time()
        n429 = nbusy = 0
        while not stop.is_set():
            try:
                result = solve(q)
                break
            except Exception as e:  # noqa: BLE001
                kind = error_kind(e)
                if kind == "402":
                    if not stop.is_set():
                        print(f"API ERROR (402, out of credit) at question {q['question_id']}: top up, then run the same command again.", flush=True)
                    stop.set()
                    return None
                if kind == "other":
                    raise            # a real error (bad parameter, code bug): stop and fix
                if kind == "429":
                    n429 += 1
                    if n429 > 3:
                        stop.set()
                        return None
                    print(f"  [{q['question_id']}] rate limited (429), waiting 65 s... ({n429}/3)", flush=True)
                    time.sleep(65)
                    continue
                nbusy += 1
                if nbusy > 5:
                    stop.set()
                    return None
                print(f"  [{q['question_id']}] transient error ({type(e).__name__}), waiting 30 s... ({nbusy}/5)", flush=True)
                time.sleep(30)
        else:
            return None

        events = result.get("events", [])
        rec = {
            "question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
            "sql": result["sql"], "seconds": round(time.time() - t0, 1),
            **usage_of(result["messages"]),
            "tool_calls_used": result.get("tool_calls_used", 0), "revisions": result.get("revisions", 0),
            "asked": result.get("asked", []), "enforced": result.get("enforced", []),
            "decisions": result.get("decisions", []),
            # decider tokens (not part of the agent's messages)
            "decide_input_tokens": sum(e.get("usage", {}).get("input_tokens", 0) for e in events if str(e.get("type")).startswith("decide")),
            "decide_output_tokens": sum(e.get("usage", {}).get("output_tokens", 0) for e in events if str(e.get("type")).startswith("decide")),
        }
        with write_lock:   # several threads write: one complete line per question
            with open(pred_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with open(trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"question_id": q["question_id"], "messages": dump_messages(result["messages"]),
                                    "events": events}, ensure_ascii=False, default=str) + "\n")
            done_count[0] += 1
            print(f"[{done_count[0]}/{len(questions)}] q{q['question_id']} {q['db_id']}: calls={rec['model_calls']} "
                  f"tools={rec['tool_calls_used']} revisions={rec['revisions']} tokens={rec['input_tokens']}+{rec['output_tokens']} "
                  f"{'OK' if rec['sql'] else 'NO SQL'} ({rec['seconds']}s)", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(solve_with_retry, questions))
    if stop.is_set():
        print("Stopped after repeated errors (out of credit, quota, or server overload). "
              "Run the same command again later to continue with the remaining questions.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
