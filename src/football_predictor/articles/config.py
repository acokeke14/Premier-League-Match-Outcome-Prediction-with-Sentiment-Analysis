"""Shared settings for the article pipeline."""
import os

from ..data import REPO_ROOT

# Raw article text stays local (data/raw/ is git-ignored).
RAW_DIR = REPO_ROOT / "data" / "raw" / "articles"
TEAM_ARTICLES_DIR = RAW_DIR / "by_team"
GUARDIAN_TAGS = REPO_ROOT / "data" / "guardian_tags.csv"     # team name -> Guardian tag id
RELEVANT_ARTICLES = RAW_DIR / "relevant_articles.csv"
VADER_SCORES = RAW_DIR / "vader_scores.csv"
ALL_SCORES = RAW_DIR / "all_sentiment_scores.csv"
EXPORT = REPO_ROOT / "data" / "article_sentiment_scores.csv"

FROM_DATE, TO_DATE = "2021-08-01", "2026-05-23"
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Every club that played in the Premier League from 2021/22 to 2025/26.
TEAMS = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Burnley", "Chelsea",
    "Crystal Palace", "Everton", "Fulham", "Ipswich Town", "Leeds United", "Leicester City",
    "Liverpool", "Luton Town", "Manchester City", "Manchester United", "Newcastle United",
    "Norwich City", "Nottingham Forest", "Sheffield United", "Southampton", "Sunderland",
    "Tottenham Hotspur", "Watford", "West Ham United", "Wolverhampton Wanderers",
]


def api_key(name):
    key = os.environ.get(name)
    if not key:
        raise SystemExit(f"Set the {name} environment variable first.")
    return key


def team_file(team):
    return TEAM_ARTICLES_DIR / f"{team.replace(' ', '_')}.csv"
