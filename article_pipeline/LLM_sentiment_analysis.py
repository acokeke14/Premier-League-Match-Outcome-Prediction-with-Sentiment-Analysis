import csv
import os
import time
import json
from google import genai
from google.genai import types
from google.genai import errors


# records the start time so total elapsed runtime can be printed at the end
run_start = time.time()


# Gemini API key - hardcoded here for this script's use
api_key = "api_key"

# input: the shared VADER-scored article file (all 27 clubs, already relevance-filtered)
INPUT_CSV = "traditional_sentiment_scores.csv"

# output: same rows, with two new LLM sentiment columns appended
OUTPUT_CSV = "all_sentiment_scores.csv"

# checkpoint file path, derived from the output path so it always sits alongside it
CHECKPOINT_FILE = OUTPUT_CSV.replace(".csv", "_checkpoint.json")

# Gemini model used to score sentiment
MODEL_NAME = "gemini-3.5-flash-lite"

# how often (in articles processed) to print a progress update line
PROGRESS_EVERY = 50

# extra retry layer on top of whatever retries the Gemini SDK already does internally
MAX_RETRIES = 5

# backoff wait time in seconds - multiplied by attempt number so each retry waits longer than the last
BASE_BACKOFF_SECONDS = 5

# creates the Gemini client used for every API call in this script
client = genai.Client(api_key=api_key)

# toggles whether token-usage/cost estimate lines get printed during and after the run
PRINT_TOKEN_USAGE = True

# defines the exact JSON shape Gemini must return - enforced by the API itself (response_schema below),
# so the response never needs defensive parsing for missing/extra fields. Unlike the relevance-filter
# script's boolean output, this asks for a continuous float score plus a short one-sentence justification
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

# prompt template - {team}/{title}/{body} are filled in per-article inside judge_sentiment(). Explicitly
# scoped to sentiment about {team} specifically (not overall article tone/quality), and anchored to the
# same -1.0 to +1.0 continuous scale VADER's own compound score uses, so the two methods are directly
# comparable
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

    # fills the prompt template in with this specific article's team/title/body
    prompt = PROMPT_TEMPLATE.format(team=team, title=title, body=body_text)

    # retry loop - tries up to MAX_RETRIES times before giving up on this article entirely
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # the actual Gemini API call - temperature=0 for consistent/deterministic sentiment scores,
            # response_mime_type + response_schema force the strict JSON shape defined above
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RESPONSE_SCHEMA,
                    temperature=0,
                ),
            )

            # defensive check: no candidates at all (e.g. content blocked) - returns None so this
            # article is left without a score rather than crashing the whole run
            if not response.candidates:
                block_reason = getattr(response.prompt_feedback, "block_reason", None)
                print(f"  [warning] no candidates returned (block_reason={block_reason})")
                return None, f"no candidates returned (block_reason={block_reason})", response.usage_metadata

            # defensive check: candidate exists but didn't finish normally (e.g. cut off, safety filter)
            finish_reason = response.candidates[0].finish_reason
            if finish_reason not in (None, "STOP"):
                print(f"  [warning] finish_reason={finish_reason}")
                return None, f"non-standard finish_reason: {finish_reason}", response.usage_metadata

            # defensive check: candidate finished normally but text is still somehow empty
            if response.text is None:
                print("  [warning] empty response text")
                return None, "empty response text", response.usage_metadata

            # parses the JSON text response into a dict and pulls out the two expected fields
            parsed = json.loads(response.text)
            return parsed["sentiment_score"], parsed.get("reasoning", ""), response.usage_metadata

        except errors.ClientError as e:
            # covers rate limits / quota errors not already absorbed by the SDK's own internal retry
            # layer - waits longer on each successive attempt (5s, 10s, 15s...) before retrying
            wait = BASE_BACKOFF_SECONDS * attempt
            print(f"  [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError) as e:
            # response came back but wasn't valid/complete JSON - not worth retrying, so this article
            # is immediately left without a score rather than burning through retry attempts
            print(f"  [warning] could not parse model output: {e}")
            return None, "unparseable model output", None

    # every retry attempt failed - gives up on this specific article
    print("  [error] exceeded max retries — skipping this article")
    return None, "max retries exceeded", None


# ---------------------------------------------------------------------------
# CHECKPOINTING
# ---------------------------------------------------------------------------

# loads the checkpoint dict from disk, if it exists - returns an empty dict on first-ever run.
# Unlike the relevance-filter script (checkpointed per-club-file), this script only ever processes
# one input file, so the checkpoint here just needs a single {INPUT_CSV: last_row_or_"DONE"} entry
def load_checkpoint():
    if os.path.isfile(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            content = f.read().strip()
            if content:
                return json.loads(content)
    return {}


# writes the current checkpoint dict back to disk, overwriting the previous version
def save_checkpoint(checkpoint):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


# ---------------------------------------------------------------------------
# LOAD INPUT
# ---------------------------------------------------------------------------

# reads the whole input file up front as raw tuples (not pandas) - the input is semicolon-delimited,
# not comma-delimited, to safely handle comma-containing article body text
with open(INPUT_CSV, 'r', encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f, delimiter=";")

    # reads the header row separately so its column names can be used to look up indices below
    header = next(reader, None)
    if header is None:
        print("No data in File")
        data = []
    else:
        # loads every remaining row into memory as a list of tuples
        data = [tuple(row) for row in reader]

# stops the script immediately if the input file turned out to have no article rows at all
if not data:
    raise SystemExit("No articles to process.")

# looks up the column positions needed below, by name, so the script doesn't depend on a fixed
# column order in the input file
title_idx = header.index("title")
body_idx = header.index("body_text")
club_idx = header.index("club")

# builds the output file's header: the original columns, plus the two new LLM sentiment columns
output_header = header + ["llm_sentiment_score", "llm_sentiment_reasoning"]

# ---------------------------------------------------------------------------
# RESUME LOGIC
# ---------------------------------------------------------------------------
# loads whatever checkpoint progress already exists (empty dict if this is a fresh run)
checkpoint = load_checkpoint()

# if this exact input file was already fully processed in a previous run, stop immediately
if checkpoint.get(INPUT_CSV) == "DONE":
    print(f"{INPUT_CSV} already fully processed. Nothing to do.")
    raise SystemExit

# checks whether there's a partial checkpoint (an integer row index) rather than "DONE" or nothing
already_done = checkpoint.get(INPUT_CSV)

# resumes from the row after the last completed one, or starts from row 0 if there's no progress yet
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

# running counters for this run's summary print at the end
total_tokens = 0
failed_count = 0


# opens the output file once, in append mode, and keeps the same file handle open for the whole run
# (unlike the relevance-filter script, which opens/closes a fresh handle per row) - this is why this
# script needs an explicit f.flush() below, since a single long-lived handle doesn't flush automatically
# after every write the way repeated open/close calls would
with open(OUTPUT_CSV, 'a', newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f, delimiter=";")
    if write_header:
        writer.writerow(output_header)

    # upper bound for the loop below - currently just the full data length
    row_limit = len(data) # TEMP: testing cap

    # main loop - processes one article per iteration, from start_row up to row_limit
    for index in range(start_row, row_limit):
        article = data[index]
        try:
            # pulls the three needed fields out of this row by their looked-up column positions
            title = article[title_idx]
            body_text = article[body_idx]
            team = article[club_idx]
        except IndexError:
            # row has fewer columns than expected (malformed) - skipped rather than crashing the run,
            # and still checkpointed past so it isn't retried on a resumed run
            print(f"[{index + 1}] skipping — malformed row (too few columns)")
            checkpoint[INPUT_CSV] = index
            save_checkpoint(checkpoint)
            continue

        # calls Gemini to score this article's sentiment towards `team`
        sentiment_score, reasoning, usage = judge_sentiment(title, body_text, team)

        # accumulates token usage across the run - usage can be None if the call never got a response
        # at all, so this always falls back to 0 rather than crashing on None.total_token_count
        tokens_used = usage.total_token_count if usage is not None else 0
        total_tokens += tokens_used
        if sentiment_score is None:
            failed_count += 1

        # writes this row out regardless of outcome (unlike the relevance filter, which only writes
        # relevant rows) - every input row gets a corresponding output row here, with a None score/
        # reasoning if the call ultimately failed, so output row count always equals input row count
        row_out = list(article) + [sentiment_score, reasoning]
        writer.writerow(row_out)
        f.flush()  # ensure the row is actually on disk before the checkpoint says it's done

        # updates the checkpoint after every single article (not just every batch) so a crash never
        # loses more than one article's worth of progress
        checkpoint[INPUT_CSV] = index
        save_checkpoint(checkpoint)

        # prints a running progress line every PROGRESS_EVERY articles (only if token-usage printing
        # is switched on)
        if PRINT_TOKEN_USAGE and (index + 1) % PROGRESS_EVERY == 0:
            print(
                f"[{index + 1}/{len(data)}] processed | "
                f"failed: {failed_count} | tokens used so far: {total_tokens}"
            )

# if the loop ran all the way to the end of the file, marks it as fully "DONE" so a future accidental
# re-run of this same INPUT_CSV is skipped instantly
if row_limit >= len(data):
    checkpoint[INPUT_CSV] = "DONE"
save_checkpoint(checkpoint)

# final summary print for this run
print(f"\nDone. {len(data) - start_row} articles processed this run.")
print(f"Output file: {OUTPUT_CSV}")
print(f"Failed/skipped articles this run: {failed_count}")

if PRINT_TOKEN_USAGE:
    print(f"Total tokens used this run: {total_tokens}")

    # cost estimate - the API only returns a single combined token count, not a separate input/output
    # split, so a fixed 95%/5% input/output ratio is assumed (articles are long, generated JSON output
    # is short) to approximate a real dollar cost from the standard per-token pricing tiers below
    STANDARD_INPUT_RATE = 0.30 / 1_000_000
    STANDARD_OUTPUT_RATE = 2.50 / 1_000_000
    est_input_tokens = total_tokens * 0.95
    est_output_tokens = total_tokens * 0.05
    est_cost = est_input_tokens * STANDARD_INPUT_RATE + est_output_tokens * STANDARD_OUTPUT_RATE
    print(f"Estimated cost this run (standard tier, approx.): ${est_cost:.2f}")

# prints total wall-clock runtime for this run, in both seconds and minutes
run_end = time.time()
elapsed = run_end - run_start
print(f"\nElapsed time: {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")