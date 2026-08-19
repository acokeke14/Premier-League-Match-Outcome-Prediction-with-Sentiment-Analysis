

import os
import time
import json
import pandas as pd
from google import genai
from google.genai import types
from google.genai import errors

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
INPUT_CSV_NAME = "filtered_Wolverhampton_Wanderers_articles.csv"

# ---------------------------------------------------------------------------
# CONFIG — these stay the same across all 27 runs
# ---------------------------------------------------------------------------
INPUT_DIR = r"C:\Users\capti\PycharmProjects\ResearchProject\fotmob_scraper\guardian\article_sets"
OUTPUT_CSV = r"C:\Users\capti\PycharmProjects\ResearchProject\fotmob_scraper\guardian\llm_relevant_all_clubs_articles.csv"
CHECKPOINT_FILE = OUTPUT_CSV.replace(".csv", "_checkpoint.json")

MODEL_NAME = "gemini-3.5-flash-lite"
PROGRESS_EVERY = 50       # print a progress line every N articles
MAX_RETRIES = 5           # extra retry layer on top of the SDK's own retries
BASE_BACKOFF_SECONDS = 5  # backoff grows with each retry attempt

INPUT_CSV = os.path.join(INPUT_DIR, INPUT_CSV_NAME)

# function that obtains the team name from the filename
def team_name_from_filename(filename):

    stem = os.path.splitext(filename)[0]          # filtered_Aston_Villa_articles
    stem = stem.removeprefix("filtered_").removesuffix("_articles")
    return stem.replace("_", " ")


TEAM_NAME = team_name_from_filename(INPUT_CSV_NAME)

# ---------------------------------------------------------------------------
# SETUP
# ---------------------------------------------------------------------------


API_key = "Api key"
client = genai.Client(api_key=API_key)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["relevant", "reason"],
}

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
# LLM CALL
# ---------------------------------------------------------------------------
def judge_relevance(title, body_text, team):
    """
    Call Gemini once for a single article.
    Always returns a 3-tuple: (relevant, reason, usage_metadata)
    - relevant is True/False, or None if the call failed after all retries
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
                print(
                    f"  [warning] no candidates returned (block_reason={block_reason}) — treating as not relevant")
                return False, f"no candidates returned (block_reason={block_reason})", response.usage_metadata

            finish_reason = response.candidates[0].finish_reason
            if finish_reason not in (None, "STOP"):
                print(f"  [warning] finish_reason={finish_reason} — treating as not relevant")
                return False, f"non-standard finish_reason: {finish_reason}", response.usage_metadata

            if response.text is None:
                print("  [warning] empty response text — treating as not relevant")
                return False, "empty response text", response.usage_metadata

            parsed = json.loads(response.text)
            return parsed["relevant"], parsed.get("reason", ""), response.usage_metadata

        except errors.ClientError as e:
            # Covers rate limits / quota errors not already absorbed by the SDK's
            # own internal retry layer (tenacity).
            wait = BASE_BACKOFF_SECONDS * attempt
            print(f"  [retry {attempt}/{MAX_RETRIES}] API error: {e}. Waiting {wait}s...")
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  [warning] could not parse model output: {e}")
            return False, "unparseable model output", None

    print("  [error] exceeded max retries — skipping this article")
    return None, "max retries exceeded", None


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    if not os.path.isfile(INPUT_CSV):
        print(f"Input file not found: {INPUT_CSV}")
        return

    checkpoint = load_checkpoint()

    if checkpoint.get(INPUT_CSV_NAME) == "DONE":
        print(f"{INPUT_CSV_NAME} ({TEAM_NAME}) already fully processed. Nothing to do.")
        return

    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

    already_done = checkpoint.get(INPUT_CSV_NAME)
    start_row = (already_done + 1) if isinstance(already_done, int) else 0
    if start_row > 0:
        print(f"Resuming {TEAM_NAME} from row {start_row}.")
    else:
        print(f"Starting {TEAM_NAME} ({len(df)} articles).")

    write_header = not os.path.isfile(OUTPUT_CSV)
    relevant_count = 0
    failed_count = 0
    total_tokens = 0

    row_limit = len(df)  # TEMP: testing cap

    for idx in range(start_row, row_limit):
        row = df.iloc[idx]
        title = str(row.get("title", ""))
        body_text = str(row.get("body_text", ""))

        if not body_text.strip():
            print(f"[{idx}] skipping — empty body_text")
            checkpoint[INPUT_CSV_NAME] = idx
            save_checkpoint(checkpoint)
            continue

        relevant, reason, usage = judge_relevance(title, body_text, TEAM_NAME)

        if relevant is None:
            failed_count += 1
        elif relevant:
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
            write_header = False

        if usage is not None:
            total_tokens += usage.total_token_count

        checkpoint[INPUT_CSV_NAME] = idx
        save_checkpoint(checkpoint)

        if (idx + 1) % PROGRESS_EVERY == 0:
            print(
                f"[{TEAM_NAME} | {idx + 1}/{len(df)}] processed | "
                f"relevant so far: {relevant_count} | failed: {failed_count} | "
                f"tokens used so far: {total_tokens}"
            )
    if row_limit >= len(df):
        checkpoint[INPUT_CSV_NAME] = "DONE"
    save_checkpoint(checkpoint)




    print(f"\n{TEAM_NAME} complete.")
    print(f"Relevant articles written: {relevant_count}")
    print(f"Failed/skipped articles:   {failed_count}")
    print(f"Total tokens used:         {total_tokens}")


if __name__ == "__main__":
    main()