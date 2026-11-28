from football_predictor.articles.gemini import Checkpoint
from football_predictor.articles.guardian import should_exclude

CLUBS = {"football/arsenal", "football/chelsea", "football/everton", "football/fulham"}


def article(title="Arsenal 2-0 Chelsea", body="Arsenal won.", tags=("football/arsenal",)):
    return {"webTitle": title, "fields": {"bodyText": body}, "tags": [{"id": t} for t in tags]}


def test_single_club_match_report_is_kept():
    assert not should_exclude(article(), CLUBS)


def test_round_up_tagged_with_many_clubs_is_excluded():
    assert should_exclude(article(tags=sorted(CLUBS)[:3]), CLUBS)


def test_numbered_list_article_is_excluded():
    assert should_exclude(article(body="1) Arsenal look sharp"), CLUBS)


def test_league_wide_column_is_excluded():
    assert should_exclude(article(title="Premier League: 10 talking points from the weekend"), CLUBS)


def test_checkpoint_resumes_after_last_completed_row(tmp_path):
    path = tmp_path / "checkpoint.json"
    checkpoint = Checkpoint(path)
    assert checkpoint.start_row("Arsenal") == 0
    checkpoint.mark("Arsenal", 41)
    assert Checkpoint(path).start_row("Arsenal") == 42
    checkpoint.mark("Arsenal", "DONE")
    assert Checkpoint(path).start_row("Arsenal") is None
