"""Step 2: keep only articles that are substantively about the club they were filed under."""
import pandas as pd

from .config import RELEVANT_ARTICLES, team_file
from .gemini import PROGRESS_EVERY, Checkpoint, Gemini

SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["relevant", "reason"],
}

PROMPT = """You are helping filter football news articles for a sentiment analysis \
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


def filter_team(team, gemini, checkpoint):
    articles = pd.read_csv(team_file(team), encoding="utf-8-sig")
    start = checkpoint.start_row(team)
    if start is None:
        print(f"{team}: already done")
        return
    print(f"{team}: {len(articles)} articles, starting at row {start}")
    kept = failed = 0
    for idx in range(start, len(articles)):
        row = articles.iloc[idx]
        body = str(row["body_text"]) if pd.notna(row["body_text"]) else ""
        if body.strip():
            answer, problem = gemini.ask(PROMPT.format(team=team, title=row["title"], body=body),
                                         SCHEMA)
            # A blocked or malformed answer counts as "not relevant"; only a call that
            # never succeeded counts as a failure.
            failed += problem == "max retries exceeded"
            if answer and answer["relevant"]:
                kept += 1
                out = row.to_frame().T.assign(club=team, llm_relevant=True,
                                              llm_reason=answer.get("reason", ""))
                out.to_csv(RELEVANT_ARTICLES, mode="a", index=False, encoding="utf-8-sig",
                           header=not RELEVANT_ARTICLES.exists())
        checkpoint.mark(team, idx)
        if (idx + 1) % PROGRESS_EVERY == 0:
            print(f"  {idx + 1}/{len(articles)} | kept {kept} | failed {failed} | "
                  f"tokens {gemini.tokens_used}")
    checkpoint.mark(team, "DONE")
    print(f"{team}: kept {kept}, failed {failed}")


def filter_relevant(teams):
    RELEVANT_ARTICLES.parent.mkdir(parents=True, exist_ok=True)
    gemini = Gemini()
    checkpoint = Checkpoint(RELEVANT_ARTICLES.with_suffix(".checkpoint.json"))
    for team in teams:
        filter_team(team, gemini, checkpoint)
