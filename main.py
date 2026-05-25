"""Small runnable example for the Sweden panel survey flow."""

import pandas as pd

from modules.chat import send_message, send_message_cohere_rag
from modules.survey import generate_question


# question_id = 'se_ge_1'
# df = pd.read_csv('data/panels/sweden_panel_with_bios.csv')

# # Pick one random respondent and use their biography as the system prompt.
# random_row = df.sample(n=1).iloc[0]




# # Continue the same conversation with the next message.
# conversation.extend(
#     [
#         {"role": "user", "content": first_prompt},
#         {"role": "assistant", "content": first_response},
#     ]
# )

# next_prompt = generate_question(question_id, initial=True)
# next_response = send_message(next_prompt, conversation=conversation)
# print(next_response)

# # continue conversation with the next message, but question set to initial=False

# conversation.extend(
#     [
#         {"role": "user", "content": next_prompt},
#         {"role": "assistant", "content": next_response},
#     ]
# )

# next_prompt = generate_question(question_id, initial=False)
# next_response = send_message(next_prompt, conversation=conversation)
# print(next_response)
# print("PIPELINE DONE!")


import os
import time
from pathlib import Path

import scipy.stats as stats
from modules.news import download_weekly_news, fetch_article
from tqdm import tqdm
import random

def run_survey(question_id, panel, attrition_rate=0.1, effort=0.5):
    """Run a survey question on a panel, post-stratify results, return survey results, extended frame.
    Args:
        question_id (str): The ID of the survey question to run.
        panel (str): The name of the panel to run the survey on.
        attrition_rate (float): The percentage of the panel that will be regenerated 
        effort (float): The expected effort that determines whether a respondent will read the news. Value between 0 and 1. Higher values means higher likelihood to read news."""
    # get today's date as YYYYMMDD (no dashes)
    # today = 2026-04-18
    # today = str(pd.to_datetime("today").normalize()).split(" ")[0].replace('-', '')
    today = pd.to_datetime("2026-04-30").strftime("%Y%m%d")
    # normall set timedelta=0, but if need be for testing purposes you can set to some time in the past
    yesterday = str(pd.to_datetime("today").normalize() - pd.Timedelta(days=5)).split(" ")[0].replace('-', '')
    today = yesterday
    news_dist = stats.lognorm(s=0.870663, loc=0, scale=32.7338)
    country_code = question_id.split('_')[0]
    questions_df = pd.read_csv("data/questions.csv")
    question_row = questions_df.loc[questions_df["id"] == question_id].iloc[0]
    source_common_name = str(question_row["news"]).strip().lower()

    # STEP 0: LOAD PANEL & DATA (incl. GDELT list)
    panel = pd.read_csv(f"data/panels/{panel}.csv")
    gdelt_path = Path(f"data/gdelt/{country_code}_{today}.csv")
    results_path = Path(f"data/panels/{country_code}_{today}_results.csv")
    # check if data/gdelt has a file that contains today's date and the country code
    gdelt_files = [f for f in os.listdir("data/gdelt") if f.endswith(".csv") and country_code in f and today in f]
    news_df = pd.read_csv('data/gdelt/gdelt_gkg_nl_sources_20260411_20260430.csv')
    # if gdelt_files:
    #     gdelt_path = Path(f"data/gdelt/{gdelt_files[0]}")
        
    # else:
    #     news_df = download_weekly_news(
    #         start_date=pd.to_datetime("2026-04-11"),
    #         end_date=pd.to_datetime("2026-04-30"),
    #         domain=f".{country_code}",
    #         save_csv=True,
    #     )

    # if news_df is None:
    #     print(f"No news dataframe available for {country_code}.")
    #     return None

    for column_name in ["title", "authors", "text"]:
        if column_name not in news_df.columns:
            news_df[column_name] = pd.NA

    # prepare chat trace columns so each prompt/response is saved per persona
    chat_cols = [
        f"{today}_system",
        f"{today}_first_prompt",
        f"{today}_first_response",
        f"{today}_prompt_news",
        f"{today}_news_answer",
        f"{today}_final_prompt",
        f"{today}_final_response",
    ]
    for c in chat_cols:
        if c not in panel.columns:
            panel[c] = pd.NA

    def save_checkpoint():
        panel.to_csv(results_path, index=False)
        news_df.to_csv(gdelt_path, index=False)

    # ENTER SURVEY LOOP
    # panel = panel.sample(10)
    for index, persona in enumerate(tqdm(panel.itertuples(), total=len(panel), desc="Surveying panel"), start=1):
        # STEP 1: INTERPRET QUESTION & GENERATE THOUGHT PROCESS
        system_prompt = str(persona.biography)
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_system"] = system_prompt
        conversation = [{"role": "system", "content": system_prompt}]
        first_prompt = generate_question(question_id, initial=True)
        first_response = send_message(first_prompt, conversation=conversation)
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_first_prompt"] = first_prompt
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_first_response"] = first_response

        conversation.extend(
            [
                {"role": "user", "content": first_prompt},
                {"role": "assistant", "content": first_response},
            ]
        )

        # BIASED COIN FLIP (lambda effort) TO DETERMINE WHETHER RESPONDENT READS NEWS
        if stats.bernoulli.rvs(effort) == 1: # reads news (p = effort)
            # STEP 2.Y: CONSTRUCT A PRELIMINARY JUDGEMENT ON THE SPOT





            # STEP 2.Y: SAMPLE NEWS AND INTERPRET 
            news_read = random.randint(0, 120)*5/20 # 0, 120 represents minutes a day spent reading news, 5 is days a week, 20 is minutes per article
            readable_news = news_df.copy()
            # readable news is news that is before the date of the survey ('date' column in persona)
            readable_news = readable_news[pd.to_datetime(readable_news['DATE']) <= pd.to_datetime(persona.date)]

            readable_news["SourceCommonName"] = readable_news["SourceCommonName"].fillna("").str.lower()
            readable_news["tone_activity"] = pd.to_numeric(readable_news["tone_activity"], errors="coerce").fillna(0)
            readable_news = readable_news[readable_news["SourceCommonName"] == source_common_name]

            if readable_news.empty:
                print(f"{persona.cell_id} has no matching articles for source {source_common_name}.")
                continue

            sample_size = max(1, min(len(readable_news), int(round(news_read))))
            sampled_articles = readable_news.sample(
                n=sample_size,
                replace=len(readable_news) < sample_size,
                weights="tone_activity",
                random_state=int(today), # for reproducibility
            )

            collected_articles = []

            for _, sampled_article in sampled_articles.iterrows():
                document_identifier = str(sampled_article["DocumentIdentifier"])
                cached_mask = news_df["DocumentIdentifier"].astype(str) == document_identifier
                cached_row = news_df.loc[cached_mask].iloc[0] if cached_mask.any() else None

                if cached_row is not None and pd.notna(cached_row.get("text")) and str(cached_row.get("text")).strip():
                    article = {
                        "title": cached_row.get("title"),
                        "authors": cached_row.get("authors"),
                        "text": cached_row.get("text"),
                    }
                else:
                    article = fetch_article(document_identifier)
                    news_df.loc[cached_mask, "title"] = article["title"]
                    news_df.loc[cached_mask, "authors"] = article["authors"]
                    news_df.loc[cached_mask, "text"] = article["text"]
                collected_articles.append(article)

            news_df.to_csv(gdelt_path, index=False)
            


            
            # STEP 3: ANSWER QUESTION
            # second_prompt = generate_question(question_id, initial=False)
            prompt_news = f"You will now be presented with a number of articles that you have read this week. Embodying your persona entirely, interpret these articles in light of the question that has been asked. Consider your previous thought process, and whether any of the information in these articles would change your mind. It is equally likely that none of these articles will change your mind and that they might not be related to the question whatsoever. Respond with a 300-600 interpretation of these articles and how they do or don't relate to the question."
            answer, citations = send_message_cohere_rag(prompt_news, conversation, collected_articles)
            panel.loc[panel.cell_id == persona.cell_id, f"{today}_newsint"] = answer
            panel.loc[panel.cell_id == persona.cell_id, f"{today}_prompt_news"] = prompt_news
            panel.loc[panel.cell_id == persona.cell_id, f"{today}_news_answer"] = answer
            # store citations and links 
            panel.loc[panel.cell_id == persona.cell_id, f"{today}_citations"] = str(citations)
            article_urls = sampled_articles["DocumentIdentifier"].tolist()
            panel.loc[panel.cell_id == persona.cell_id, f"{today}_article_urls"] = str(article_urls)

            # Add the news interpretation to conversation before answering the final question
            conversation.extend(
                [
                    {"role": "user", "content": prompt_news},
                    {"role": "assistant", "content": answer},
                ]
            )

        else: # does not read news (p = 1 - effort)
            print(f"{persona.cell_id} did not read any news.")
            # STEP 2.N: RETRIEVE PREVIOUSLY FORMED JUDGEMENT and 3 ANSWER QUESTION
        
        # STEP 4: ANSWER THE FINAL QUESTION
        second_prompt = generate_question(question_id, initial=False)
        second_response = send_message(second_prompt, conversation=conversation)
        # save the response in the dataframe
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_vote"] = second_response
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_final_prompt"] = second_prompt
        panel.loc[panel.cell_id == persona.cell_id, f"{today}_final_response"] = second_response

        if index % 5 == 0:
            save_checkpoint()

    save_checkpoint()
    # STEP 4: POST-STRATIFICATION
    # STEP 5: ATTRITION AND REPLACEMENT






run_survey("nl_validation_1", "nl_panel_validation_with_bios", attrition_rate=0.1, effort=0.5)

