"""News-sentiment pipeline: Guardian articles -> relevance filter -> VADER and LLM sentiment.

These steps call external APIs (Guardian Open Platform, Google Gemini) and
produce article text that is not redistributed in this repo, so they are here
to document how data/article_sentiment_scores.csv was made rather than to be
re-run. Keys are read from the GUARDIAN_API_KEY and GEMINI_API_KEY environment
variables.
"""
