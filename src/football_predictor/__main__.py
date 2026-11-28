"""Command-line entry point.

Examples:
    python -m football_predictor search  --model random_forest --sentiment llm --vary model_seed
    python -m football_predictor analyse --model xgboost --sentiment none
    python -m football_predictor analyse --model all --sentiment all
"""
import argparse

from .data import REPO_ROOT, SENTIMENT_VARIANTS, load_match_data
from .feature_analysis import run_feature_analysis
from .models import MODELS
from .search import run_seed_check

RESULTS_DIR = REPO_ROOT / "results"
FOLDER_NAMES = {"none": "no_sentiment", "vader": "vader_sentiment", "llm": "llm_sentiment"}


def output_dir(model, sentiment):
    return RESULTS_DIR / model / FOLDER_NAMES[sentiment]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="football_predictor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["search", "analyse"],
                        help="search: hyperparameter seed check; analyse: feature importance "
                             "and selection for the tuned model")
    parser.add_argument("--model", default="all", choices=[*MODELS, "all"])
    parser.add_argument("--sentiment", default="all", choices=[*SENTIMENT_VARIANTS, "all"])
    parser.add_argument("--vary", default="both", choices=["model_seed", "search_seed", "both"],
                        help="(search only) which random seed to vary")
    args = parser.parse_args(argv)

    models = list(MODELS) if args.model == "all" else [args.model]
    sentiments = list(SENTIMENT_VARIANTS) if args.sentiment == "all" else [args.sentiment]
    varies = ["model_seed", "search_seed"] if args.vary == "both" else [args.vary]

    for model in models:
        spec = MODELS[model]
        for sentiment in sentiments:
            out = output_dir(model, sentiment)
            out.mkdir(parents=True, exist_ok=True)
            print(f"\n##### {spec.display_name} - {sentiment} sentiment #####")
            if args.command == "analyse":
                data = load_match_data(sentiment, use_team_names=spec.uses_team_names)
                run_feature_analysis(spec, data, sentiment, out)
            else:
                for vary in varies:
                    data = load_match_data(sentiment, use_team_names=spec.uses_team_names)
                    table = run_seed_check(spec, data, vary=vary)
                    table.to_csv(out / f"search_top5_{vary}.csv", index=False)
            print(f"Results written to {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
