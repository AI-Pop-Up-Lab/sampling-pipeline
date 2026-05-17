![pipeline](pipeline.png)



# Panels
4,000 cell panels sampled at random from the stratification frames are stored in the panels directory. In the first step, these panels are then also enriched with biographies. These are likewise stored here.
# 1. Biography generator - biography.py
The first step in the pipeline is to ensure each panel is enriched by a biography. This is done at `t=0`, before any predictions are generated.
# 2. Survey question generator - survey.py
This file contains a helper function to generate the survey question. Each question that we may ask is encoded in the ``data/questions.csv`` file, and is referenced by an id in the format: ``{country code}_{question identifier}_{version}``. So a question for the Swedish general has id ``se_ge_1``. This is called once at the "INTERPRET THE QUESTION" portion of the pipeline with flag ``initial=True`` and once with forming the final judgement with flag ``initial=False``.



# NUM. News pipeline - news.py
This file contains the code for pulling news articles and sampling them. This is done through the [GDELT Project](https://www.gdeltproject.org/) for several reasons. These are:
- The API is free and open.
- The dataset is constantly updated (every 15 minutes), thus we have up to date data.
- Unlike RSS, we get an exhaustive list for any given time period. Thus we are allowed to for example get the news of a year ago.

*At the moment, when sampling news, tone activity is used as weight (i.e. "the percentage of words that were active words" from [codebook p. 10](http://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf)). The idea is that this is a proxy for very salient events, as opposed to more passive technical reports, weather forecasts, etc. Hence, a persona is more likely to read an article that is not a "clinically descriptive text" (p. 10). This is however limited, and a better measure ought to be devised. For example, the Brazilian drug war might have equally active language as an article on the war in Ukraine, but the latter is expected to be far more salient to the average persona.*

## Algorithm for scraping the news - news/scraper.py
The function here takes a language, list of IDs and dataframe. The list of IDs are the articles it needs to scrape. The function first checks if this data has already been scraped, if not, it scrapes it for each of the IDs and returns a dataframe. This is done to save on unnecessary traffic to sites, and to run faster.