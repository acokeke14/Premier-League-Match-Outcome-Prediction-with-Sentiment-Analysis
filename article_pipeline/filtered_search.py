import requests, csv

API_KEY = "api key"
#API_KEY = ""
SEARCH_URL = "https://content.guardianapis.com/search"

# creating the dict to hold each team tag
tag_dict = {}

# Opened a csv containing the guardian tags for each team and populates the tag_dict
with open("guardian_tags.csv", 'r') as f:
    reader = csv.reader(f) # creating a csv reading object
    header = next(reader, None) # this skips the header
    if header is None:
        print("No data in File")
    else:
        data = [tuple(row) for row in reader]
        tag_list = [row2[1] for row2 in data]
        #print(data)
        for i in range(len(data)):
            tag_dict[f"{data[i][0]}"] = f"{data[i][1]}"


TEAM_TAGS_PATH = "guardian_tags.csv"  # the file you uploaded

# list of all 27 teams that were in the premier league from 2021 to 2026
team_names = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
    "Ipswich Town", "Leeds United", "Leicester City", "Liverpool",
    "Luton Town", "Manchester City", "Manchester United", "Newcastle United",
    "Norwich City", "Nottingham Forest", "Sheffield United", "Southampton",
    "Sunderland", "Tottenham Hotspur", "Watford", "West Ham United",
    "Wolverhampton Wanderers",
]

TEAM_TO_PULL = "Aston Villa" # change this per team when you reuse the script


# list of the title phrases that are to be exlcuded from the dataset
EXCLUDED_TITLE_PHRASES = [
    "10 things to look out for this weekend",
    "premier league weekly awards",
    "10 talking points",
    "premier league weekend awards",
]

MAX_TEAM_TAGS_ALLOWED = 2  # exclude if MORE than this many team tags appear



# def load_team_tags(path):
#     """Returns {team_name: guardian_tag} and the set of all tag values."""
#     team_tags = {}
#     with open(path, newline="", encoding="utf-8-sig") as f:
#         for row in csv.DictReader(f):
#             team_tags[row["team_name"]] = row["guardian_tag"]
#     return team_tags



# outlines and implements the exclusion rules for implementing articles into the dataset
def should_exclude(article, all_team_tags_set):
    '''

    :param article: inputted article pulled from the API  - This is a nested dictionary
    :param all_team_tags_set: This is a set of the 27 team tags corresponding to the PL teams in the dataset
    :return: True/False depending on whether the article conforms to the rules
    '''

    # pulls the fields sub dictionary from the raw article dict of JSON responses
    fields = article.get("fields", {})

    # pulls the body text from the fields dictionary
    body_text = fields.get("bodyText", "")

    # pulls the web title from the raw article dict
    title = article.get("webTitle", "")

    # pulls the associated tag dicts from the raw article dict. This is a list of dicts
    tags = article.get("tags", [])


    # rule 1: more than 2 team tags

    # pulls all of the tags from 'tags' variable and stores them in a set.
    tag_ids = {t["id"] for t in tags}

    # creates a new set that is the intersection of tag_ids and all_team_tags_set
    team_tags_present = tag_ids & all_team_tags_set

    # # rule 1: if more than 2 team tags are present, the article is excluded - return True
    if len(team_tags_present) > MAX_TEAM_TAGS_ALLOWED:
        return True


    # rule 2: if body text starts with "1)", the article is excluded - return True
    if body_text.strip().startswith("1)"):
        return True

    # rule 3: if the article contains any excluded title phrases, the article is excluded - return True
    title_lower = title.lower()
    if any(phrase in title_lower for phrase in EXCLUDED_TITLE_PHRASES):
        return True

    # else return False
    return False


# creates an initial team tags set from tags gathered in the above code
all_team_tags_set = set(tag_list)

# creates a variable holding the team tag for the club for which articles are being searched for
team_tag = tag_dict[TEAM_TO_PULL]# team_tags - tag_dict


# defined API parameters
params = {
    "tag": team_tag,
    "from-date": "2021-08-01",
    "to-date": "2026-05-23",
    "show-fields": "headline,byline,bodyText",
    "show-tags": "keyword",
    "order-by": "oldest",
    "page-size": 50,
    "api-key": API_KEY,
}


import os
os.makedirs("article_sets", exist_ok=True)
output_path = f"article_sets/filtered_{TEAM_TO_PULL}_articles.csv"

# figure out how many pages of articles there are
params["page"] = 1
response = requests.get(SEARCH_URL, params=params)
response.raise_for_status()

# saving the total number of pages as a variable from the initial prompt response
data = response.json()["response"]

total_results = data["total"]
total_pages = data["pages"]

# printing cleanliness
print(f"The API found {total_results} results.")
print(f"Number of pages to download: {total_pages}")

# variables to track articles written vs excluded
articles_written = 0
articles_excluded = 0


# main section that sends requests and writes results into a csv
with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["title", "published_date", "url", "byline", "body_text"])

    # for loop that calls the api for each page and either excludes or includes the articles on each page
    for page_number in range(1, total_pages + 1):
        params["page"] = page_number

        response = requests.get(SEARCH_URL, params=params)
        response.raise_for_status()

        page_data = response.json()["response"]
        results = page_data["results"]

        print(f"Processing page {page_number} of {total_pages}")

        # rules to make sure article is both an actual article and obeys the rules
        for article in results:
            if article.get("type") != "article":
                continue

            # implements the should exclude function defined above
            if should_exclude(article, all_team_tags_set):
                articles_excluded += 1
                continue

            fields = article.get("fields", {})

            # writes each valid article into the club specific CSV
            writer.writerow([
                article.get("webTitle", ""),
                article.get("webPublicationDate", ""),
                article.get("webUrl", ""),
                fields.get("byline", ""),
                fields.get("bodyText", ""),
            ])

            articles_written += 1


summary_path = "metadata_summary.csv"
total_articles = articles_written + articles_excluded # note that the above logic excludes any non article
# found by the api
file_exists = os.path.isfile(summary_path)

# writes the metadata results to its own csv
with open(summary_path, "a", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["team_name", "total_articles", "articles_written", "articles_excluded"])
    writer.writerow([TEAM_TO_PULL, total_articles, articles_written, articles_excluded])

# printing cleanliness
print(f"Written {articles_written} articles to {output_path}")
print(f"Excluded {articles_excluded} articles based on filter rules")