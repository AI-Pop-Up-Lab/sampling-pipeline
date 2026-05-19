![pipeline](pipeline.png)



# Panels
4,000 cell panels sampled at random from the stratification frames are stored in the panels directory. In the first step, these panels are then also enriched with biographies. These are likewise stored here.
# 1. Biography generator - biography.py
The first step in the pipeline is to ensure each panel is enriched by a biography. This is done at `t=0`, before any predictions are generated.
# 2. Survey question generator - survey.py
This file contains a helper function to generate the survey question. Each question that we may ask is encoded in the ``data/questions.csv`` file, and is referenced by an id in the format: ``{country code}_{question identifier}_{version}``. So a question for the Swedish general has id ``se_ge_1``. This is called once at the "INTERPRET THE QUESTION" portion of the pipeline with flag ``initial=True`` and once with forming the final judgement with flag ``initial=False``.



# 3. News pipeline - news.py
This file contains the code for pulling news articles and sampling them. This is done through the [GDELT Project](https://www.gdeltproject.org/) for several reasons. These are:
- The API is free and open.
- The dataset is constantly updated (every 15 minutes), thus we have up to date data.
- Unlike RSS, we get an exhaustive list for any given time period. Thus we are allowed to for example get the news of a year ago.

*At the moment, when sampling news, tone activity is used as weight (i.e. "the percentage of words that were active words" from [codebook p. 10](http://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf)). The idea is that this is a proxy for very salient events, as opposed to more passive technical reports, weather forecasts, etc. Hence, a persona is more likely to read an article that is not a "clinically descriptive text" (p. 10). This is however limited, and a better measure ought to be devised. For example, the Brazilian drug war might have equally active language as an article on the war in Ukraine, but the latter is expected to be far more salient to the average persona in Europe.*

The news for a given country is acquiring by downloading GDELT's news list and filtering for only the given week. Run ``download_weekly_news()`` to get the list as a csv in ``data/gdelt`` under the file name ``{country_code}_{today's date}.csv``. 

Use function ``fetch_article()`` to return a ``dict`` with fields: ``title``, ``text``, ``authors``. 

17/05/2026 - The functions in ``modules/news/scraper.py`` are obsolete right now.

# 4. Chat modules - chat.py 
This module contains two different submodules. The first is called initially and whenever the persona does not read the news; this is the ``send_messsage(message, conversation)`` function. The second functions the exact same, except it also takes as parameter a list of dictionaries in the format outputted by ``fetch_article()``; this is the ``send_message_cohere_rag(message, conversation, articles)`` function.

## ``send_message()``
This function takes as input a message to be sent, as well as a conversation object. It returns the response. This function calls the Azure Foundry.
## ``send_message_cohere_rag()``
This function takes as input a message to be sent, as well as a conversation object and a list of articles. It returns the response. This function calls the Cohere platform.

