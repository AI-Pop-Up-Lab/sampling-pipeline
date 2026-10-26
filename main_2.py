"""Small runnable example for the Sweden panel survey flow."""

import pandas as pd

from modules.chat import send_message, send_message_cohere_rag
from modules.survey import generate_question
import hashlib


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
from modules.biography import populate_panel
from modules.news import download_weekly_news, fetch_article
from tqdm import tqdm
import random


CHECKPOINT_INTERVAL = 5


def _panel_paths(country_code):
    base_dir = Path("data/panels")
    retired_dir = base_dir / "retired"
    snapshots_dir = base_dir / "snapshots"
    retired_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    active_path = base_dir / f"2026_36_usa_panel_votes_2.csv"
    retired_path = retired_dir / f"{country_code}_panel_retired.csv"
    return active_path, retired_path, snapshots_dir


def _load_or_initialize_panel(panel_name, active_path):
    if active_path.exists():
        return pd.read_csv(active_path)

    panel_df = pd.read_csv(f"data/panels/{panel_name}.csv")
    panel_df.to_csv(active_path, index=False)
    return panel_df


def _save_progress(panel_df, active_path):
    panel_df.to_csv(active_path, index=False)


def _archive_retired_panelists(retired_rows, retired_path):
    if retired_rows.empty:
        return

    if retired_path.exists():
        retired_df = pd.read_csv(retired_path)
        retired_df = pd.concat([retired_df, retired_rows], ignore_index=True)
        if "cell_id" in retired_df.columns:
            retired_df = retired_df.drop_duplicates(subset=["cell_id"], keep="last")
    else:
        retired_df = retired_rows

    retired_df.to_csv(retired_path, index=False)


def _snapshot_path(country_code, panel_date, snapshots_dir):
    return snapshots_dir / f"{country_code}_{panel_date}_snapshots.csv"


def _clear_wave_columns(panel_df):
    wave_columns = [
        column_name
        for column_name in panel_df.columns
        if len(column_name) >= 9 and column_name[:8].isdigit() and column_name[8] == "_"
    ]
    for column_name in wave_columns:
        panel_df[column_name] = pd.NA
    return panel_df


def _country_name(country_code):
    return {
        "se": "Sweden",
        "nl": "Netherlands",
        "dk": "Denmark",
        "us": "United States"
    }.get(country_code, country_code.upper())


def _build_replacement_panelists(panel_name, country_code, active_columns, excluded_ids, replacement_count, panel_date):
    if replacement_count <= 0:
        return pd.DataFrame(columns=active_columns)

    strat_path = Path(f"data/stratification_frames/{country_code}_strat_frame.csv")
    if not strat_path.exists():
        return pd.DataFrame(columns=active_columns)

    source_panel = pd.read_csv(strat_path)
    replacement_pool = source_panel.copy()
    if "cell_id" in replacement_pool.columns:
        replacement_pool = replacement_pool[~replacement_pool["cell_id"].isin(excluded_ids)]

    if replacement_pool.empty:
        return pd.DataFrame(columns=active_columns)

    sample_size = min(replacement_count, len(replacement_pool))
    sample_weights = None
    if "N" in replacement_pool.columns:
        sample_weights = pd.to_numeric(replacement_pool["N"], errors="coerce").fillna(0)
        if float(sample_weights.sum()) <= 0:
            sample_weights = None

    replacement_pool = replacement_pool.sample(
        n=sample_size,
        replace=False,
        weights=sample_weights,
        random_state=int(panel_date),
    ).copy()

    if "past_vote" not in replacement_pool.columns and "party" in replacement_pool.columns:
        replacement_pool["past_vote"] = replacement_pool["party"]
    if "biography" not in replacement_pool.columns:
        replacement_pool["biography"] = pd.NA

    replacement_pool = populate_panel(
        replacement_pool,
        _country_name(country_code),
        delay_seconds=0.01,
        checkpoint_path=str(Path("data/panels/snapshots") / f"{country_code}_{panel_date}_replacement_bios.csv"),
    )
    replacement_pool = replacement_pool.reindex(columns=active_columns, fill_value=pd.NA)
    replacement_pool = _clear_wave_columns(replacement_pool)
    return replacement_pool


def run_survey(question_id, panel, panel_date, attrition_rate=0.1, effort=0.5):
    """Run a survey question on a panel, post-stratify results, return survey results, extended frame.
    Args:
        question_id (str): The ID of the survey question to run.
        panel (str): The name of the panel to run the survey on.
        attrition_rate (float): The percentage of the panel that will be regenerated 
        effort (float): The expected effort that determines whether a respondent will read the news. Value between 0 and 1. Higher values means higher likelihood to read news."""
    # normalize the panel date to YYYYMMDD (no dashes)
    panel_date = pd.to_datetime(panel_date).normalize().strftime("%Y%m%d")
    print(panel_date)
    panel_end_date = pd.to_datetime(panel_date)
    # news_dist = stats.lognorm(s=0.870663, loc=0, scale=32.7338) - OBSOLETE
    country_code = question_id.split('_')[0]
    active_path, retired_path, snapshots_dir = _panel_paths(country_code)
    snapshot_path = _snapshot_path(country_code, panel_date, snapshots_dir)
    questions_df = pd.read_csv("data/questions.csv")
    question_row = questions_df.loc[questions_df["id"] == question_id].iloc[0]
    source_common_name = str(question_row["news"]).strip().lower()

    # STEP 0: LOAD PANEL & DATA (incl. GDELT list)
    gdelt_path = Path(f"data/gdelt/{country_code}_{panel_date}.csv")
    print(panel_date)
    # check if data/gdelt has a file that contains the panel date and the country code
    gdelt_files = [f for f in os.listdir("data/gdelt") if f.endswith(".csv") and country_code in f and panel_date in f]
    print(f"printing gdelt_files: {gdelt_files}")
    if gdelt_files:
        gdelt_path = Path(f"data/gdelt/{gdelt_files[0]}")
        news_df = pd.read_csv(gdelt_path)
    else:
        news_df = download_weekly_news(
            start_date=panel_end_date - pd.Timedelta(days=7),
            end_date=panel_end_date,
            domain=f".com",
            save_csv=True,
        )

    if news_df is None:
        print(f"No news dataframe available for {country_code}.")
        return None

    for column_name in ["title", "authors", "text"]:
        if column_name not in news_df.columns:
            news_df[column_name] = pd.NA
    turnout_column = f"{panel_date}_turnout"

    if question_id == "us_midterms_turnout": # temporary fix
        vote_column = f"{panel_date}_turnout"
    else:
        vote_column = f"{panel_date}_vote"
    newsint_column = f"{panel_date}_newsint"
    citations_column = f"{panel_date}_citations"
    urls_column = f"{panel_date}_article_urls"
    conversation_column = f"{panel_date}_conversation"

    panel_df = _load_or_initialize_panel(
        panel,
        active_path,
    )

    for column_name in [vote_column, turnout_column, newsint_column, citations_column, urls_column]:
        if column_name not in panel_df.columns:
            panel_df[column_name] = pd.NA

    # ENTER SURVEY LOOP
    completed_count = int(panel_df[vote_column].notna().sum())
    pending_panel = panel_df[panel_df[vote_column].isna()]

    if pending_panel.empty:
        panel_df.to_csv(snapshot_path, index=False)
        _save_progress(panel_df, active_path)
        return panel_df

    for persona in tqdm(pending_panel.itertuples(), total=len(pending_panel), desc="Surveying panel"):
        turnout_val = panel_df.at[persona.Index, turnout_column]
        
        # if persona's turnout column == "Did not vote", skip to next persona
        if pd.notna(turnout_val) and "Yes" in turnout_val:
            panel_df.at[persona.Index, vote_column] = "Did not vote"
            completed_count += 1
            if completed_count % CHECKPOINT_INTERVAL == 0:
                _save_progress(panel_df, active_path)
            continue
        # if persona.state_cd is {state}-{district num} if district num is less than 10, add leading zero
        persona_state_cd = str(persona.state_cd)
        if '-' in persona_state_cd:
            state, district_num = persona_state_cd.split('-')
            if len(district_num) < 2:
                persona_state_cd = f"{state}-0{district_num}"
        # TEMP FIX in above lines!!!!!!!! -danielius
        # STEP 1: INTERPRET QUESTION & GENERATE THOUGHT PROCESS
        system_prompt = f"{str(persona.biography)} \n {str(persona.events_interpretation)}"
        conversation = [{"role": "system", "content": system_prompt}]
        first_prompt = generate_question(question_id, initial=True, district=persona_state_cd)
        first_response = send_message(first_prompt, conversation=conversation)
        state = persona.state

        conversation.extend(
            [
                {"role": "user", "content": first_prompt},
                {"role": "assistant", "content": first_response},
            ]
        )
        bio = str(persona.biography)
        seed = int.from_bytes(
            hashlib.sha256(bio.encode("utf-8")).digest(),
            byteorder="big"
        ) + int(panel_date)
        seed %= 2**32


        # BIASED COIN FLIP (lambda effort) TO DETERMINE WHETHER RESPONDENT READS NEWS
        if stats.bernoulli.rvs(effort, random_state=seed) == 1: # reads news (p = effort)
            # STEP 2.Y: CONSTRUCT A PRELIMINARY JUDGEMENT ON THE SPOT





            # STEP 2.Y: SAMPLE NEWS AND INTERPRET 
            media_diet = eval(str(persona.media_diet) if pd.notna(persona.media_diet) else "[]")
            random.seed(seed)
            news_read = random.randint(0, 120)*5/20 # 0, 120 represents minutes a day spent reading news, 5 is days a week, 20 is minutes per article
            readable_news = news_df.copy()
            readable_news["SourceCommonName"] = readable_news["SourceCommonName"].fillna("").str.lower()
            readable_news["tone_activity"] = pd.to_numeric(readable_news["tone_activity"], errors="coerce").fillna(0)
            # filter the news_df to only include articles from sources in the media diet
            readable_news = readable_news[readable_news["SourceCommonName"].isin(media_diet)]

            if readable_news.empty:
                print(f"{persona.cell_id} has no matching articles for sources {media_diet}.")
                continue

            sample_size = max(1, min(len(readable_news), int(round(news_read))))
            sampled_articles = readable_news.sample(
                n=sample_size,
                replace=len(readable_news) < sample_size,
                weights="tone_activity",
                random_state=seed, # for reproducibility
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
            prompt_news = f"You will now be presented with a number of articles that you have read this week. Embodying your persona entirely, interpret these articles in light of the question that has been asked. Consider your previous thought process, and whether any of the information in these articles would change your mind. It is equally likely that none of these articles will change your mind and that they might not be related to the question whatsoever. Respond with a 300-600 interpretation of these articles and how they do or don't relate to the question. This represents your internal thought process, thus minimise any social desirability you might have in answering, given that this is an entirely private answer."
            answer, citations = send_message_cohere_rag(prompt_news, conversation, collected_articles)
            panel_df.at[persona.Index, newsint_column] = answer
            # store citations and links 
            panel_df.at[persona.Index, citations_column] = str(citations)
            article_urls = sampled_articles["DocumentIdentifier"].tolist()
            panel_df.at[persona.Index, urls_column] = str(article_urls)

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
        # turnout_prompt = generate_turnout_question(state) # this should later be adjusted to work for 
        # turnout_response = send_message(turnout_prompt, conversation=conversation)
        # conversation.extend(
        #     [
        #         {"role": "user", "content": turnout_prompt},
        #         {"role": "assistant", "content": turnout_response},
        #     ]
        # )
        # if turnout_response.strip().lower() == "yes":
        #     panel_df.at[persona.Index, vote_column] = "Did not vote"
        #     completed_count += 1
        #     if completed_count % CHECKPOINT_INTERVAL == 0:
        #         _save_progress(panel_df, active_path)
        #     continue
        second_prompt = generate_question(question_id, initial=False, district=persona_state_cd)
        second_response = send_message(second_prompt, conversation=conversation)
        # save the response in the dataframe
        panel_df.at[persona.Index, vote_column] = second_response
        panel_df.at[persona.Index, conversation_column] = str(conversation)
        completed_count += 1

        if completed_count % CHECKPOINT_INTERVAL == 0:
            _save_progress(panel_df, active_path)

    # attrition_count = int(round(len(panel_df) * attrition_rate)) if attrition_rate > 0 else 0
    # print(attrition_count)
    # if attrition_rate > 0 and attrition_count == 0 and len(panel_df) > 0:
    #     attrition_count = 1

    # if attrition_count > 0:
    #     active_ids = set(panel_df["cell_id"]) if "cell_id" in panel_df.columns else set()
    #     retired_indices = panel_df.sample(n=min(attrition_count, len(panel_df)), random_state=int(panel_date)).index
    #     retired_rows = panel_df.loc[retired_indices].copy()
    #     retired_rows["retired_at"] = panel_date

    # if attrition_count > 0:
    #     panel_df = panel_df.drop(index=retired_indices).reset_index(drop=True)
    #     _archive_retired_panelists(retired_rows, retired_path)

    #     replacement_rows = _build_replacement_panelists(
    #         panel,
    #         country_code,
    #         panel_df.columns,
    #         active_ids.union(set(retired_rows["cell_id"])) if "cell_id" in retired_rows.columns else active_ids,
    #         replacement_count=len(retired_rows),
    #         panel_date=panel_date,
    #     )
    #     if not replacement_rows.empty:
    #         panel_df = pd.concat([panel_df, replacement_rows], ignore_index=True)
    #         if "cell_id" in panel_df.columns:
    #             panel_df = panel_df.drop_duplicates(subset=["cell_id"], keep="first").reset_index(drop=True)

    panel_df.to_csv(snapshot_path, index=False)

    _save_progress(panel_df, active_path)
    news_df.to_csv(gdelt_path, index=False)   
    # STEP 4: POST-STRATIFICATION
    # STEP 5: ATTRITION AND REPLACEMENT
    return panel_df






def main():
    while True:
        try:
            panel_date = (pd.to_datetime("12-09-2026", format="%d-%m-%Y").normalize() - pd.Timedelta(days=7)).strftime("%Y%m%d")
            # print('starting survey 1')
            run_survey("us_midterms_turnout", "us_panel_active_2", panel_date=panel_date)
            print('starting survey 2')
            run_survey("us_midterms_1", "us_panel_active_2", panel_date=panel_date)
            break
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"Survey crashed: {exc}. Restarting in 2 seconds...")
            time.sleep(2)


if __name__ == "__main__":
    main()

