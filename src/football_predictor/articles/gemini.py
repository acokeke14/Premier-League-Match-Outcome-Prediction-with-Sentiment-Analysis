"""Structured Gemini calls with retries, and a resumable loop over rows."""
import json
import time

from .config import GEMINI_MODEL, api_key

MAX_RETRIES = 5
BACKOFF_SECONDS = 5
PROGRESS_EVERY = 50


class Gemini:
    """Ask Gemini for JSON matching `schema`; temperature 0 for repeatable answers."""

    def __init__(self, model=GEMINI_MODEL):
        from google import genai   # imported here so the rest of the package works without it
        self.client = genai.Client(api_key=api_key("GEMINI_API_KEY"))
        self.model = model
        self.tokens_used = 0

    def ask(self, prompt, schema):
        """Return (parsed JSON, None) or (None, reason it failed)."""
        from google.genai import errors, types
        config = types.GenerateContentConfig(response_mime_type="application/json",
                                             response_schema=schema, temperature=0)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt,
                                                               config=config)
            except errors.ClientError as error:   # rate limits and transient errors
                wait = BACKOFF_SECONDS * attempt
                print(f"  API error ({error}); retry {attempt}/{MAX_RETRIES} in {wait}s")
                time.sleep(wait)
                continue
            if response.usage_metadata is not None:
                self.tokens_used += response.usage_metadata.total_token_count or 0
            if not response.candidates:
                return None, f"blocked ({getattr(response.prompt_feedback, 'block_reason', None)})"
            finish = response.candidates[0].finish_reason
            if finish not in (None, "STOP"):
                return None, f"finish_reason {finish}"
            try:
                return json.loads(response.text), None
            except (TypeError, json.JSONDecodeError):
                return None, "unparseable output"
        return None, "max retries exceeded"


class Checkpoint:
    """Remembers how far through each input a long API run has got, so it can resume."""

    def __init__(self, path):
        self.path = path
        self.state = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else {}

    def start_row(self, key):
        done = self.state.get(key)
        return None if done == "DONE" else (done + 1 if isinstance(done, int) else 0)

    def mark(self, key, value):
        self.state[key] = value
        self.path.write_text(json.dumps(self.state))
