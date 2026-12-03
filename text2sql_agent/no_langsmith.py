"""Never send traces (questions, SQL, prompts) to LangSmith.

Some machines have LANGSMITH_* variables that turn tracing on. This module sets them to "false" for the current
process only; it must be imported before langchain/langsmith (common.py imports it first). Machine settings are not
touched. To allow tracing, set BIRD_ALLOW_LANGSMITH=1 before running.
"""
import os

if os.environ.get("BIRD_ALLOW_LANGSMITH") != "1":
    for _k in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        os.environ[_k] = "false"
