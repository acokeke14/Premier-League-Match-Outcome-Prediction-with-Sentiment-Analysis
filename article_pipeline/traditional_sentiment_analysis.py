
import vaderSentiment
import csv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer



INPUT_CSV = "llm_relevant_all_clubs_articles.csv"
OUTPUT_CSV = "traditional_sentiment_scores.csv"

analyzer = SentimentIntensityAnalyzer()


with open(INPUT_CSV, 'r', encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f) # creating a csv reading object
    header = next(reader, None) # this skips the header
    if header is None:
        print("No data in File")
    else:
        data = [tuple(row) for row in reader]

# i want this to write the appropriate data into the associated row of a copy of the initial llm filtered
# article dataset

title_idx = header.index("title")
body_idx = header.index("body_text")


output_header = header + ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]



with open(OUTPUT_CSV, 'w', newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f, delimiter=";")
    writer.writerow(output_header)

    for index, article in enumerate(data):
        try:
            text = article[title_idx] + ". " + article[body_idx]
        except IndexError:
            print(f"[{index + 1}] skipping — malformed row (too few columns)")
            continue


        # combining title and body text to be analyzed
        #text = article[title_idx] + ". " + article[body_idx]
        scores = analyzer.polarity_scores(text)

        # Keep every original column, then append the four VADER scores.
        row_out = list(article) + [
            scores["neg"],
            scores["neu"],
            scores["pos"],
            scores["compound"],
        ]
        writer.writerow(row_out)

        if (index + 1) % 1000 == 0:
            print(f"[{index + 1}/{len(data)}] processed")

    print(f"Done. {len(data)} articles written to {OUTPUT_CSV}.")



#print(scores)

