"""Fake models for running the code paths without any API call.

ReplayLLM (run.py --replay <run dir>): for each question, returns in order the AI replies recorded in
<run dir>/traces.jsonl for that question (the question is recognised by its first message, the prompt). When the code
asks back differently from the real run and the recorded replies run out, it repeats the last recorded reply (usually
the final SQL). Used to check that the checks, rewrites and traces run on real conversations; NOT a measure of accuracy.

FixedDecider (run.py --replay, selection.py --fake-decider): a decider that always gives the same kind of answer.
"""
import json
import re
import uuid
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content or [])


def _key(prompt: str) -> str:
    """Key that identifies a question: the prompt without the reading rules (from "How to read the question" to
    "Output Format:"), so conversations recorded with an earlier wording of the rules can still be replayed.
    A prompt without that part is kept as is."""
    return re.sub(r"\n\nHow to read the question.*?(?=\n\nOutput Format:)", "", prompt, flags=re.S)


class ReplayLLM(BaseChatModel):
    replies: dict          # prompt (first message) -> [recorded AI replies]

    @classmethod
    def from_run(cls, run_dir: str) -> "ReplayLLM":
        d = Path(run_dir)
        replies = {}
        for line in (d / "traces.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r["messages"]
            if msgs and msgs[0]["role"] == "human":
                replies[_key(_text(msgs[0]["content"]))] = [m for m in msgs if m["role"] == "ai"]
        return cls(replies=replies)

    @property
    def _llm_type(self) -> str:
        return "replay"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = _key(_text(messages[0].content))
        recorded = self.replies.get(prompt)
        if recorded is None:
            raise KeyError("replay: this prompt is not in traces.jsonl (the prompt changed since the recorded run)")
        n = sum(1 for m in messages if isinstance(m, AIMessage))
        if n < len(recorded):          # recorded replies left: return the next one, tool calls included
            m = recorded[n]
            tool_calls = [{"name": t["name"], "args": t["args"], "id": f"call_{uuid.uuid4().hex[:8]}"}
                          for t in m.get("tool_calls") or []]
        else:                          # none left: repeat the last reply without tool calls (so the loop ends)
            m, tool_calls = (recorded[-1] if recorded else {"content": "no recorded reply"}), []
        msg = AIMessage(content=_text(m["content"]), tool_calls=tool_calls,
                        usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FixedDecider(BaseChatModel):
    """A FAKE decider for no-API runs. answer:
      "open": every point "open" (the default path);
      a label, e.g. "A" or "B": every point picks that label and quotes the first line of the question (a real quote,
      so the "decided" path runs);
      "bad": quotes a sentence that is not in the question (the "bad_quote" path)."""
    answer: str = "open"

    @property
    def _llm_type(self) -> str:
        return "fixed-decider"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = _text(messages[-1].content)
        n = len(re.findall(r"^Point \d+ \(", prompt, re.M))
        m = re.search(r"evidence explaining meanings\):\n(.+)", prompt)
        first = (m.group(1) if m else "").strip()
        pts = []
        for k in range(1, n + 1):
            if self.answer == "open":
                pts.append({"point": k, "right": "open", "sentence": "", "why": "fixed", "guess": "A"})
            elif self.answer == "bad":
                pts.append({"point": k, "right": ["A"], "sentence": "a sentence that is not in the question", "why": "fixed"})
            else:
                pts.append({"point": k, "right": [self.answer], "sentence": first, "why": "fixed"})
        msg = AIMessage(content=json.dumps({"points": pts, "overall_guess": 1}),
                        usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])
