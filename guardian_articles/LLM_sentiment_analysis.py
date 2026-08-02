
import csv
import os
import time
import json
from google import genai
from google.genai import types
from google.genai import errors



run_start = time.time()


api_key = "api_key"

INPUT_CSV = "traditional_sentiment_scores.csv"
OUTPUT_CSV = "all_sentiment_scores.csv"
CHECKPOINT_FILE = OUTPUT_CSV.replace(".csv", "_checkpoint.json")

MODEL_NAME = "gemini-3.5-flash-lite"
PROGRESS_EVERY = 50
MAX_RETRIES = 5
BASE_BACKOFF_SECONDS = 5
client = genai.Client(api_key=api_key)

PRINT_TOKEN_USAGE = True

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment_score": {
            "type": "number",
            "description": "A continuous score from -1.0 (most negative) to 1.0 (most positive), on the same scale as a standard sentiment compound score.",
        },
        "reasoning": {
            "type": "string",
            "description": "One brief sentence explaining the score.",
        },
    },
    "required": ["sentiment_score", "reasoning"],
}

PROMPT_TEMPLATE = """You are helping analyze football news articles for a sentiment analysis \
research project. Decide how positive or negative the article below is about {team}'s performance, \
results, form, or prospects — not the overall writing quality or tone of the article in general.

Score this as a continuous decimal from -1.0 to 1.0 (e.g. -0.6, 0.15, 0.85), on the same scale as a \
standard sentiment compound score. Use these as rough anchors, not fixed buckets:
+1.0 = describes a dominant, excellent performance or result for {team}
+0.5 = describes a solid, encouraging performance or positive news for {team}
 0.0 = genuinely neutral or factual, OR a balanced mix of positive and negative content
-0.5 = describes a poor performance or disappointing news for {team}
-1.0 = describes a very poor performance, heavy defeat, or crisis for {team}

Base your judgment only on content that reflects on {team} specifically, not on the general \
quality of the football on display or events involving other clubs.

Title: {title}

Body text:
{body}

Respond only with the requested JSON. Keep "reasoning" to one brief sentence.
"""

def judge_sentiment(title, body_text, team):
    """
    Call Gemini once for a single article.
    Always returns a 3-tuple: (sentiment_score, reasoning, usage_metadata)
    - sentiment_score is an int from -1 to 1, or None if the call failed after all retries
    - usage_metadata is None if unavailable (e.g. failed/unparsed call)
    """
    prompt = PROMPT_TEMPLATE.format(team=team, title=title, body=body_text)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                    temperature=0,
                ),
            )

            if not response.candidates:
                block_reason = getattr(response.prompt_feedback, "block_reason", None)
                print(f"  [warning] no candidates returned (block_reason={block_reason})")
                return None, f"no candidates returned (block_reason={block_reason})", response.usage_metadata

            finish_reason = response.candidates[0].finish_reason
            if finish_reason not in (None, "STOP"):
                print(f"  [warning] finish_reason={finish_reason}")
                return None, f"non-standard finish_reason: {finish_reason}", response.usage_metadata

            if response.text is None:
                print("  [warning] empty response text")
                return None, "empty response text", response.usage_metadata

            parsed = json.loads(response.text)
            return parsed["sentiment_score"], parsed.get("reasoning", ""), response.usage_metadata

        except errors.ClientError as e:
            wait = BASE_BACKOFF_SECONDS * attempt
            print(f"  [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  [warning] could not parse model output: {e}")
            return None, "unparseable model output", None

    print("  [error] exceeded max retries — skipping this article")
    return None, "max retries exceeded", None


# ---------------------------------------------------------------------------
# CHECKPOINTING
# ---------------------------------------------------------------------------

def load_checkpoint():
    if os.path.isfile(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            content = f.read().strip()
            if content:
                return json.loads(content)
    return {}


def save_checkpoint(checkpoint):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


# ---------------------------------------------------------------------------
# LOAD INPUT
# ---------------------------------------------------------------------------
with open(INPUT_CSV, 'r', encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f, delimiter=";")
    header = next(reader, None)
    if header is None:
        print("No data in File")
        data = []
    else:
        data = [tuple(row) for row in reader]

if not data:
    raise SystemExit("No articles to process.")

title_idx = header.index("title")
body_idx = header.index("body_text")
club_idx = header.index("club")

output_header = header + ["llm_sentiment_score", "llm_sentiment_reasoning"]

# ---------------------------------------------------------------------------
# RESUME LOGIC
# ---------------------------------------------------------------------------
checkpoint = load_checkpoint()

if checkpoint.get(INPUT_CSV) == "DONE":
    print(f"{INPUT_CSV} already fully processed. Nothing to do.")
    raise SystemExit

already_done = checkpoint.get(INPUT_CSV)
start_row = (already_done + 1) if isinstance(already_done, int) else 0

# Only write the header if we're starting fresh (row 0) or the output file
# doesn't exist yet — a resumed run appends to what's already there instead.
write_header = (start_row == 0)

if start_row > 0:
    print(f"Resuming from row {start_row} (checkpoint found).")
else:
    print(f"Starting fresh ({len(data)} articles).")

# ---------------------------------------------------------------------------
# PROCESS + WRITE
# ---------------------------------------------------------------------------
total_tokens = 0
failed_count = 0


with open(OUTPUT_CSV, 'a', newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f, delimiter=";")
    if write_header:
        writer.writerow(output_header)

    row_limit = len(data) # TEMP: testing cap
    for index in range(start_row, row_limit):
        article = data[index]
        try:
            title = article[title_idx]
            body_text = article[body_idx]
            team = article[club_idx]
        except IndexError:
            print(f"[{index + 1}] skipping — malformed row (too few columns)")
            checkpoint[INPUT_CSV] = index
            save_checkpoint(checkpoint)
            continue

        sentiment_score, reasoning, usage = judge_sentiment(title, body_text, team)

        tokens_used = usage.total_token_count if usage is not None else 0
        total_tokens += tokens_used
        if sentiment_score is None:
            failed_count += 1

        row_out = list(article) + [sentiment_score, reasoning]
        writer.writerow(row_out)
        f.flush()  # ensure the row is actually on disk before the checkpoint says it's done

        checkpoint[INPUT_CSV] = index
        save_checkpoint(checkpoint)

        if PRINT_TOKEN_USAGE and (index + 1) % PROGRESS_EVERY == 0:
            print(
                f"[{index + 1}/{len(data)}] processed | "
                f"failed: {failed_count} | tokens used so far: {total_tokens}"
            )

if row_limit >= len(data):
    checkpoint[INPUT_CSV] = "DONE"
save_checkpoint(checkpoint)

print(f"\nDone. {len(data) - start_row} articles processed this run.")
print(f"Output file: {OUTPUT_CSV}")
print(f"Failed/skipped articles this run: {failed_count}")

if PRINT_TOKEN_USAGE:
    print(f"Total tokens used this run: {total_tokens}")

    STANDARD_INPUT_RATE = 0.30 / 1_000_000
    STANDARD_OUTPUT_RATE = 2.50 / 1_000_000
    est_input_tokens = total_tokens * 0.95
    est_output_tokens = total_tokens * 0.05
    est_cost = est_input_tokens * STANDARD_INPUT_RATE + est_output_tokens * STANDARD_OUTPUT_RATE
    print(f"Estimated cost this run (standard tier, approx.): ${est_cost:.2f}")

run_end = time.time()
elapsed = run_end - run_start
print(f"\nElapsed time: {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")