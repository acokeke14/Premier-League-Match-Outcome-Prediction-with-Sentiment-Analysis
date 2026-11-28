"""Steps 3-5: VADER and LLM sentiment for each relevant article, then the shareable export.

VADER is a fixed, lexicon-based scorer; the LLM is asked for a score on the same
-1 to 1 scale but judged on the club specifically, so the two can be compared.
"""
import pandas as pd

from .config import ALL_SCORES, EXPORT, RELEVANT_ARTICLES, VADER_SCORES
from .gemini import PROGRESS_EVERY, Checkpoint, Gemini

LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment_score": {
            "type": "number",
            "description": "A continuous score from -1.0 (most negative) to 1.0 (most positive), "
                           "on the same scale as a standard sentiment compound score.",
        },
        "reasoning": {"type": "string", "description": "One brief sentence explaining the score."},
    },
    "required": ["sentiment_score", "reasoning"],
}

LLM_PROMPT = """You are helping analyze football news articles for a sentiment analysis \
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

EXPORT_COLUMNS = ["published_date", "club", "url", "vader_neg", "vader_neu", "vader_pos",
                  "vader_compound", "llm_sentiment_score"]


def score_vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    articles = pd.read_csv(RELEVANT_ARTICLES, encoding="utf-8-sig")
    text = articles["title"].fillna("") + ". " + articles["body_text"].fillna("")
    scores = pd.DataFrame([analyzer.polarity_scores(t) for t in text])
    articles[["vader_neg", "vader_neu", "vader_pos", "vader_compound"]] = (
        scores[["neg", "neu", "pos", "compound"]].to_numpy())
    articles.to_csv(VADER_SCORES, index=False, encoding="utf-8-sig")
    print(f"VADER scored {len(articles)} articles")


def score_llm():
    articles = pd.read_csv(VADER_SCORES, encoding="utf-8-sig")
    checkpoint = Checkpoint(ALL_SCORES.with_suffix(".checkpoint.json"))
    start = checkpoint.start_row("articles")
    if start is None:
        print("LLM sentiment already done")
        return
    gemini = Gemini()
    failed = 0
    for idx in range(start, len(articles)):
        row = articles.iloc[idx]
        answer, problem = gemini.ask(
            LLM_PROMPT.format(team=row["club"], title=row["title"], body=row["body_text"]),
            LLM_SCHEMA)
        score = answer["sentiment_score"] if answer else None   # failures stay blank
        failed += score is None
        out = row.to_frame().T.assign(llm_sentiment_score=score,
                                      llm_sentiment_reasoning=answer["reasoning"] if answer else problem)
        out.to_csv(ALL_SCORES, mode="a", index=False, encoding="utf-8-sig",
                   header=not ALL_SCORES.exists())
        checkpoint.mark("articles", idx)
        if (idx + 1) % PROGRESS_EVERY == 0:
            print(f"  {idx + 1}/{len(articles)} | failed {failed} | tokens {gemini.tokens_used}")
    checkpoint.mark("articles", "DONE")
    print(f"LLM sentiment done: {failed} failures, {gemini.tokens_used} tokens")


def export():
    """Write the shareable per-article scores (no article text) to data/."""
    scores = pd.read_csv(ALL_SCORES, encoding="utf-8-sig")
    scores[EXPORT_COLUMNS].to_csv(EXPORT, index=False)
    print(f"Wrote {len(scores)} articles to {EXPORT}")
