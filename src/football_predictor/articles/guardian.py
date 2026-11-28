"""Step 1: download each club's Guardian articles, dropping obvious non-club pieces."""
import csv

import requests

from .config import FROM_DATE, GUARDIAN_TAGS, TEAM_ARTICLES_DIR, TO_DATE, api_key, team_file

SEARCH_URL = "https://content.guardianapis.com/search"
PAGE_SIZE = 50
# Round-up columns that cover the whole league rather than one club.
EXCLUDED_TITLE_PHRASES = [
    "10 things to look out for this weekend",
    "premier league weekly awards",
    "10 talking points",
    "premier league weekend awards",
]
MAX_CLUB_TAGS = 2   # an article tagged with more clubs than this is a round-up
COLUMNS = ["title", "published_date", "url", "byline", "body_text"]


def load_team_tags(path=GUARDIAN_TAGS):
    """Team name -> Guardian tag id (e.g. "football/arsenal")."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    return {team: tag for team, tag in rows}


def should_exclude(article, club_tags):
    """True for round-ups and list pieces, which carry no single-club sentiment."""
    tag_ids = {tag["id"] for tag in article.get("tags", [])}
    if len(tag_ids & club_tags) > MAX_CLUB_TAGS:
        return True
    if article.get("fields", {}).get("bodyText", "").strip().startswith("1)"):
        return True     # numbered list articles
    title = article.get("webTitle", "").lower()
    return any(phrase in title for phrase in EXCLUDED_TITLE_PHRASES)


def _search(params, page):
    response = requests.get(SEARCH_URL, params={**params, "page": page}, timeout=60)
    response.raise_for_status()
    return response.json()["response"]


def collect_team(team, tags):
    params = {
        "tag": tags[team], "from-date": FROM_DATE, "to-date": TO_DATE,
        "show-fields": "headline,byline,bodyText", "show-tags": "keyword",
        "order-by": "oldest", "page-size": PAGE_SIZE, "api-key": api_key("GUARDIAN_API_KEY"),
    }
    club_tags = set(tags.values())
    first_page = _search(params, 1)
    written = excluded = 0
    TEAM_ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(team_file(team), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for page in range(1, first_page["pages"] + 1):
            results = (first_page if page == 1 else _search(params, page))["results"]
            for article in results:
                if article.get("type") != "article":
                    continue
                if should_exclude(article, club_tags):
                    excluded += 1
                    continue
                fields = article.get("fields", {})
                writer.writerow([article.get("webTitle", ""), article.get("webPublicationDate", ""),
                                 article.get("webUrl", ""), fields.get("byline", ""),
                                 fields.get("bodyText", "")])
                written += 1
    print(f"{team}: kept {written} articles, excluded {excluded}")
    return {"team": team, "articles_kept": written, "articles_excluded": excluded}


def collect(teams):
    tags = load_team_tags()
    return [collect_team(team, tags) for team in teams]
