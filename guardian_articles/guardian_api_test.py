import requests, csv

API_KEY = "76dd3cd9-1edd-494f-a857-63b69b8e6765"
URL = "https://content.guardianapis.com/search"

team_names = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
    "Ipswich Town", "Leeds United", "Leicester City", "Liverpool",
    "Luton Town", "Manchester City", "Manchester United", "Newcastle United",
    "Norwich City", "Nottingham Forest", "Sheffield United", "Southampton",
    "Sunderland", "Tottenham Hotspur", "Watford", "West Ham United",
    "Wolverhampton Wanderers",
]


params = {
    "tag": "football/arsenal",
    "from-date": "2021-08-01",
    "to-date": "2026-05-23",
    "show-fields": "headline,byline,bodyText",
    "order-by": "oldest",
    "page-size": 50,
    "api-key": API_KEY,
}

output_path = "arsenal_articles.csv"

# Request the first page so that we can find out
# how many pages of results exist.
params["page"] = 1

response = requests.get(URL, params=params)
response.raise_for_status()

data = response.json()["response"]

total_results = data["total"]
total_pages = data["pages"]

print(f"The API found {total_results} results.")
print(f"Number of pages to download: {total_pages}")

articles_written = 0

# with open(
#     output_path,
#     "w",
#     newline="",
#     encoding="utf-8-sig",
# ) as f:
#
#     writer = csv.writer(f)
#
#     writer.writerow([
#         "title",
#         "published_date",
#         "url",
#         "byline",
#         "body_text",
#     ])
# # total_pages
#     # Go through page 1, page 2, page 3, and so on.
#     for page_number in range(1, total_pages + 1):
#
#         params["page"] = page_number
#
#         response = requests.get(URL, params=params)
#         response.raise_for_status()
#
#         page_data = response.json()["response"]
#         results = page_data["results"]
#
#         print(
#             f"Processing page {page_number} "
#             f"of {total_pages}"
#         )
#
#         for article in results:
#
#             # Keep only results classified as articles.
#             if article.get("type") != "article":
#                 continue
#
#             fields = article.get("fields", {})
#
#             writer.writerow([
#                 article.get("webTitle", ""),
#                 article.get("webPublicationDate", ""),
#                 article.get("webUrl", ""),
#                 fields.get("byline", ""),
#                 fields.get("bodyText", ""),
#             ])
#
#             articles_written += 1
#
# print(f"Written {articles_written} articles to {output_path}")

# add wordcount limit to determine what articles get written into the CSV?

'''
general response format from guardian API-----------------------------

{
  "response": {
    "status": "ok",
    "userTier": "developer",
    "total": 47,
    "startIndex": 1,
    "pageSize": 10,
    "currentPage": 1,
    "pages": 5,
    "orderBy": "newest",
    "results": [
      {
        "id": "football/2021/aug/18/arsenal-chelsea-preview",
        "type": "article",
        "sectionId": "football",
        "sectionName": "Football",
        "webPublicationDate": "2021-08-18T14:30:00Z",
        "webTitle": "Arsenal v Chelsea: match preview",
        "webUrl": "https://www.theguardian.com/football/2021/aug/18/arsenal-chelsea-preview",
        "apiUrl": "https://content.guardianapis.com/football/2021/aug/18/arsenal-chelsea-preview",
        "fields": {
          "headline": "Arsenal v Chelsea: match preview",
          "byline": "Jane Example",
          "bodyText": "Arsenal will look to bounce back from their opening-day defeat when they host Chelsea on Sunday...",
          "wordcount": "612"
        },
        "tags": [
          {
            "id": "football/arsenal",
            "type": "keyword",
            "sectionId": "football",
            "sectionName": "Football",
            "webTitle": "Arsenal",
            "webUrl": "https://www.theguardian.com/football/arsenal",
            "apiUrl": "https://content.guardianapis.com/football/arsenal"
          },
          {
            "id": "football/chelsea",
            "type": "keyword",
            "sectionId": "football",
            "sectionName": "Football",
            "webTitle": "Chelsea",
            "webUrl": "https://www.theguardian.com/football/chelsea",
            "apiUrl": "https://content.guardianapis.com/football/chelsea"
          },
          {
            "id": "football/premierleague",
            "type": "keyword",
            "sectionId": "football",
            "sectionName": "Football",
            "webTitle": "Premier League",
            "webUrl": "https://www.theguardian.com/football/premierleague",
            "apiUrl": "https://content.guardianapis.com/football/premierleague"
          }
        ],
        "isHosted": false,
        "pillarId": "pillar/sport",
        "pillarName": "Sport"
      }
    ]
  }
}
'''