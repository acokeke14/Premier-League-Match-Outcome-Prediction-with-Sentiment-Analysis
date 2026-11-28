import os
import time
import json
import pandas as pd
from google import genai
from google.genai import types
from google.genai import errors

#----------------------------------------------------------------------------------------------------------
# team name list - used here to keep a reference of all 27 clubs in the dataset window.
# Not actually looped over in this script, since it's run once per club via INPUT_CSV_NAME below

team_names111 = [
    "Arsenal", "Aston_Villa", "Bournemouth", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal_Palace", "Everton", "Fulham",
    "Ipswich_Town", "Leeds_United", "Leicester_City", "Liverpool",
    "Luton_Town", "Manchester_City", "Manchester_United", "Newcastle_United",
    "Norwich_City", "Nottingham_Forest", "Sheffield_United", "Southampton",
    "Sunderland", "Tottenham_Hotspur", "Watford", "West_Ham_United",
    "Wolverhampton_Wanderers",
]

# ---------------------------------------------------------------------------
# CONFIG — change this one line for each of the 27 clubs
# ---------------------------------------------------------------------------

# this is the only line that needs changing between club runs - swap in the next club's filtered
# articles file and re-run
INPUT_CSV_NAME = "filtered_Wolverhampton_Wanderers_articles.csv"

# ---------------------------------------------------------------------------
# CONFIG — these stay the same across all 27 runs
# ---------------------------------------------------------------------------

# folder holding all 27 clubs' filtered_<Team>_articles.csv files (output of filtered_search.py)
INPUT_DIR = r"C:\Users\capti\PycharmProjects\ResearchProject\fotmob_scraper\guardian\article_sets"

# single shared output file - every club's LLM-judged-relevant articles get appended here across all 27 runs
OUTPUT_CSV = r"C:\Users\capti\PycharmProjects\ResearchProject\fotmob_scraper\guardian\llm_relevant_all_clubs_articles.csv"

# checkpoint file path, derived from the output path so it always sits alongside it
CHECKPOINT_FILE = OUTPUT_CSV.replace(".csv", "_checkpoint.json")

# Gemini model used to judge relevance
MODEL_NAME = "gemini-3.5-flash-lite"

# how often (in articles processed) to print a progress update line
PROGRESS_EVERY = 50       # print a progress line every N articles

# extra retry layer on top of whatever retries the Gemini SDK already does internally
MAX_RETRIES = 5           # extra retry layer on top of the SDK's own retries

# backoff wait time in seconds - multiplied by attempt number so each retry waits longer than the last
BASE_BACKOFF_SECONDS = 5  # backoff grows with each retry attempt

# builds the full input file path from the folder + this run's filename
INPUT_CSV = os.path.join(INPUT_DIR, INPUT_CSV_NAME)

# function that obtains the team name from the filename
def team_name_from_filename(filename):

    # strips the file extension, leaving e.g. filtered_Aston_Villa_articles
    stem = os.path.splitext(filename)[0]          # filtered_Aston_Villa_articles

    # removes the fixed "filtered_" prefix and "_articles" suffix, leaving just the underscored team name
    stem = stem.removeprefix("filtered_").removesuffix("_articles")

    # swaps underscores back to spaces so the team name reads naturally (used in prompts/output)
    return stem.replace("_", " ")


# derives this run's team name once, from the configured input filename above
TEAM_NAME = team_name_from_filename(INPUT_CSV_NAME)

# ---------------------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------------------


# Gemini API key - hardcoded here for this script's use
API_key = "Api key"

# creates the Gemini client used for every API call in this script
client = genai.Client(api_key=API_key)

# defines the exact JSON shape Gemini must return - enforced by the API itself (response_schema below),
# so the response never needs defensive parsing for missing/extra fields
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["relevant", "reason"],
}

# prompt template - {team}/{title}/{body} are filled in per-article inside judge_relevance(). Explicitly
# defines what counts as relevant vs not (round-ups, passing mentions, and transfer rumours are all
# excluded) so the LLM's relevance judgment matches this project's sentiment-signal requirements
PROMPT_TEMPLATE = """You are helping filter football news articles for a sentiment analysis \
research project. Decide whether the article below is SUBSTANTIVELY about {team}, in a way \
that would carry a genuine, usable sentiment signal about {team} specifically.

Mark it as NOT relevant if the article:
- Only mentions {team} in passing while being mainly about another team, competition, or topic
- Is a multi-fixture round-up or "talking points" style article covering many teams
- Is primarily about a transfer target, rumour, or a player who has not yet joined {team}
- Is about league business, or the sport in general with no real focus on {team}

Mark it as relevant if the article is clearly, primarily about {team} — for example, a match report, \
club news, player/manager commentary, or club-specific analysis.

Title: {title}

Body text:
{body}

Respond only with the requested JSON.
"""


# ---------------------------------------------------------------------------
# CHECKPOINTING
# ---------------------------------------------------------------------------
# Checkpoint format: {"filtered_Arsenal_articles.csv": "DONE", "filtered_Aston_Villa_articles.csv": 214, ...}
# Keyed by input filename (not just club name) so it stays correct even if
# you re-run the same club

# loads the checkpoint dict from disk, if it exists - returns an empty dict on first-ever run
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
# LLM CALL
# ---------------------------------------------------------------------------
def judge_relevance(title, body_text, team):
    """
    Call Gemini once for a single article.
    Always returns a 3-tuple: (relevant, reason, usage_metadata)
    - relevant is True/False, or None if the call failed after all retries
    - usage_metadata is None if unavailable (e.g. failed/unparsed call)
    """

    # fills the prompt template in with this specific article's team/title/body
    prompt = PROMPT_TEMPLATE.format(team=team, title=title, body=body_text)

    # retry loop - tries up to MAX_RETRIES times before giving up on this article entirely
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # the actual Gemini API call - temperature=0 for consistent/deterministic relevance judgments,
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

            # defensive check: no candidates at all (e.g. content blocked) - treated as "not relevant"
            # rather than crashing, so one bad article doesn't halt the whole 27-club run
            if not response.candidates:
                block_reason = getattr(response.prompt_feedback, "block_reason", None)
                print(
                    f"  [warning] no candidates returned (block_reason={block_reason}) — treating as not relevant")
                return False, f"no candidates returned (block_reason={block_reason})", response.usage_metadata

            # defensive check: candidate exists but didn't finish normally (e.g. cut off, safety filter) -
            # again treated as not relevant rather than crashing
            finish_reason = response.candidates[0].finish_reason
            if finish_reason not in (None, "STOP"):
                print(f"  [warning] finish_reason={finish_reason} — treating as not relevant")
                return False, f"non-standard finish_reason: {finish_reason}", response.usage_metadata

            # defensive check: candidate finished normally but text is still somehow empty
            if response.text is None:
                print("  [warning] empty response text — treating as not relevant")
                return False, "empty response text", response.usage_metadata

            # parses the JSON text response into a dict and pulls out the two expected fields
            parsed = json.loads(response.text)
            return parsed["relevant"], parsed.get("reason", ""), response.usage_metadata

        except errors.ClientError as e:
            # Covers rate limits / quota errors not already absorbed by the SDK's
            # own internal retry layer (tenacity).
            # waits longer on each successive attempt (5s, 10s, 15s...) before retrying
            wait = BASE_BACKOFF_SECONDS * attempt
            print(f"  [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError) as e:
            # response came back but wasn't valid/complete JSON - not worth retrying, so this article
            # is immediately marked not relevant rather than burning through retry attempts
            print(f"  [warning] could not parse model output: {e}")
            return False, "unparseable model output", None

    # every retry attempt failed - gives up on this specific article, returns None so the caller can
    # count it separately from genuine "not relevant" judgments
    print("  [error] exceeded max retries — skipping this article")
    return None, "max retries exceeded", None


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():

    # bails out early with a clear message if the configured input file doesn't actually exist
    if not os.path.isfile(INPUT_CSV):
        print(f"Input file not found: {INPUT_CSV}")
        return

    # loads whatever checkpoint progress already exists (empty dict if this is a fresh run)
    checkpoint = load_checkpoint()

    # if this exact input file was already fully processed in a previous run, skip it entirely
    if checkpoint.get(INPUT_CSV_NAME) == "DONE":
        print(f"{INPUT_CSV_NAME} ({TEAM_NAME}) already fully processed. Nothing to do.")
        return

    # reads this club's filtered article CSV into a dataframe
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

    # checks whether this file has a partial checkpoint (an integer row index) rather than "DONE" or nothing
    already_done = checkpoint.get(INPUT_CSV_NAME)

    # resumes from the row after the last completed one, or starts from row 0 if there's no progress yet
    start_row = (already_done + 1) if isinstance(already_done, int) else 0
    if start_row > 0:
        print(f"Resuming {TEAM_NAME} from row {start_row}.")
    else:
        print(f"Starting {TEAM_NAME} ({len(df)} articles).")

    # only write a CSV header if the shared output file doesn't already exist (i.e. this is the very
    # first club/row ever written to it)
    write_header = not os.path.isfile(OUTPUT_CSV)

    # running counters for this run's summary print at the end
    relevant_count = 0
    failed_count = 0
    total_tokens = 0

    # upper bound for the loop below - currently just the full dataframe length
    row_limit = len(df)  # TEMP: testing cap

    # main loop - processes one article per iteration, from start_row up to row_limit
    for idx in range(start_row, row_limit):

        # pulls this row out of the dataframe by position
        row = df.iloc[idx]

        # reads title/body_text defensively, falling back to an empty string if either column is missing
        title = str(row.get("title", ""))
        body_text = str(row.get("body_text", ""))

        # skips articles with no usable body text - nothing for the LLM to judge, and checkpoints past
        # it immediately so it isn't retried on a resumed run
        if not body_text.strip():
            print(f"[{idx}] skipping — empty body_text")
            checkpoint[INPUT_CSV_NAME] = idx
            save_checkpoint(checkpoint)
            continue

        # calls Gemini to judge this article's relevance to TEAM_NAME
        relevant, reason, usage = judge_relevance(title, body_text, TEAM_NAME)

        if relevant is None:
            # every retry attempt failed for this article - counted separately from "not relevant"
            failed_count += 1
        elif relevant:
            # article judged relevant - tags it with the club name + LLM verdict/reason and appends
            # it as a new row directly onto the shared output CSV
            relevant_count += 1
            row_out = row.copy()
            row_out["club"] = TEAM_NAME
            row_out["llm_relevant"] = True
            row_out["llm_reason"] = reason
            pd.DataFrame([row_out]).to_csv(
                OUTPUT_CSV,
                mode="a",
                header=write_header,
                index=False,
                encoding="utf-8-sig",
            )
            # header is only ever written once - on the very first row appended across the whole run
            write_header = False
        # (articles judged not relevant are simply not written anywhere - only relevant rows survive
        # into the shared output file)

        # accumulates token usage across the run, when the API actually returned usage metadata
        if usage is not None:
            total_tokens += usage.total_token_count

        # updates the checkpoint after every single article (not just every batch) so a crash never
        # loses more than one article's worth of progress
        checkpoint[INPUT_CSV_NAME] = idx
        save_checkpoint(checkpoint)

        # prints a running progress line every PROGRESS_EVERY articles
        if (idx + 1) % PROGRESS_EVERY == 0:
            print(
                f"[{TEAM_NAME} | {idx + 1}/{len(df)}] processed | "
                f"relevant so far: {relevant_count} | failed: {failed_count} | "
                f"tokens used so far: {total_tokens}"
            )

    # if the loop ran all the way to the end of the file, marks this club as fully "DONE" so a future
    # accidental re-run of this same INPUT_CSV_NAME is skipped instantly
    if row_limit >= len(df):
        checkpoint[INPUT_CSV_NAME] = "DONE"
    save_checkpoint(checkpoint)



    # final summary print for this club's run
    print(f"\n{TEAM_NAME} complete.")
    print(f"Relevant articles written: {relevant_count}")
    print(f"Failed/skipped articles:   {failed_count}")
    print(f"Total tokens used:         {total_tokens}")


if __name__ == "__main__":
    main()