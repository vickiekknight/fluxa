"""One place that creates Gemini clients, so the API version and fluxa's
role-based model assignments live together.

    from common.gemini import (
        CODE_MODEL, DEFAULT_MODEL, INTAKE_MODEL, REFEREE_MODEL, VIDEO_GRADER_MODEL,
        make_client,
    )
    client = make_client()                    # or make_client(api_key, timeout_s=300)
    client.models.generate_content(model=INTAKE_MODEL, ...)

Every client uses the Gemini API's v1beta. google-genai 3.x defaults to v1,
which rejects structured JSON output ("JSON mode is not enabled for api
version v1. Use api version v1beta instead") -- found when the Isaac Sim 5.1
rebuild pulled 3.5.0 (2026-11-18) and every parse and asset search fell back.
The parser and asset search need structured output; reward-designer's plain
text calls work on either, and share the setting so all calls behave alike.

Imports google-genai only inside make_client, so importing this module needs
neither the package nor an API key.
"""
import os

API_VERSION = "v1beta"

# Modality / role split across the pipeline (Setup B):
#   - INTAKE_MODEL: fast structured lookup & request parsing (task_parser,
#     asset-library word expansion and asset picking).
#   - CODE_MODEL: code & spec authoring (env-builder, reward-designer reward/DR
#     code synthesis, and compute-matched Eureka / DrEureka / RDA baselines).
#   - VIDEO_GRADER_MODEL: embodied spatial perception & rollout video grading
#     (reward-designer subtask split and Step 7 rollout grading).
#   - REFEREE_MODEL: locked independent VLM judge on held-out test set H
#     (reward-designer Step 18, distinct from VIDEO_GRADER_MODEL to avoid
#     self-preference bias).
INTAKE_MODEL = "gemini-4-hydrogen"
CODE_MODEL = "gemini-4-neon"
VIDEO_GRADER_MODEL = "gemini-robotics-er-2-preview"
REFEREE_MODEL = "gemini-4-carbon"

# Backwards-compatible default for current helper callers (task_parser and
# asset-library search). reward-designer currently pins its own model in
# cfg/*.yaml until the RDA + DR rewrite switches it to CODE_MODEL /
# VIDEO_GRADER_MODEL / REFEREE_MODEL above.
DEFAULT_MODEL = INTAKE_MODEL


def make_client(api_key=None, timeout_s=None):
    """A google-genai Client on API_VERSION. timeout_s bounds each request;
    without it a request that never gets an answer blocks forever."""
    from google import genai
    from google.genai import types

    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set; add it to the repo-root .env (see README)")
    options = {"api_version": API_VERSION}
    if timeout_s:
        options["timeout"] = int(timeout_s * 1000)
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(**options))
