"""One place that creates Gemini clients, so the API version and fluxa's
default model live together.

    from common.gemini import DEFAULT_MODEL, make_client
    client = make_client()                    # or make_client(api_key, timeout_s=300)
    client.models.generate_content(model=DEFAULT_MODEL, ...)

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
# fluxa's helper model: the task parser and asset search. reward-designer
# names its own in cfg/*.yaml (eureka.model), which falls back to this.
DEFAULT_MODEL = "gemini-3.8-flash"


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
