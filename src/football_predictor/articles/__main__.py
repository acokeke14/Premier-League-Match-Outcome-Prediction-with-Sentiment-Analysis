"""Run the article pipeline one step at a time.

    python -m football_predictor.articles collect [--team "Aston Villa"]
    python -m football_predictor.articles filter  [--team ...]
    python -m football_predictor.articles vader
    python -m football_predictor.articles llm
    python -m football_predictor.articles export
"""
import argparse

from . import guardian, relevance, sentiment
from .config import TEAMS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="football_predictor.articles", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["collect", "filter", "vader", "llm", "export"])
    parser.add_argument("--team", choices=TEAMS, help="one club only (collect/filter)")
    args = parser.parse_args(argv)
    teams = [args.team] if args.team else TEAMS

    if args.step == "collect":
        guardian.collect(teams)
    elif args.step == "filter":
        relevance.filter_relevant(teams)
    elif args.step == "vader":
        sentiment.score_vader()
    elif args.step == "llm":
        sentiment.score_llm()
    else:
        sentiment.export()


if __name__ == "__main__":
    main()
