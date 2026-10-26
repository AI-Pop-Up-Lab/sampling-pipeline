# from curses.panel import panel
import time
import pandas as pd
import numpy as np
from pathlib import Path

try:
    from chat import send_message, send_message_cohere_rag
except:
    from modules.chat import send_message, send_message_cohere_rag

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable, total=None):
        return iterable
    

def get_articles(path):
    df = pd.read_csv(path)
    articles = []
    for _, row in df.iterrows():
        if row.get('state') == 'National': title = f"{row.get('year')} in the United States"
        else: title = f"{row.get('year')} in {row.get('state')}"

        articles.append({
            "title": title,
            "text": row.get("text") or "",
        })
    return articles

def create_panel():
    # strat_frame_path = 'data/stratification_frames/us_strat_frame.csv'
    # df = pd.read_csv(strat_frame_path)
    # panel = df.sample(n=8000, random_state=42, weights=df['N']).reset_index(drop=True)
    panel = pd.read_csv('data/panels/us_panel_1_2.csv')
    # random age from age_group: e.g. 18-24 -> random age between 18 and 24 or 83-100 if age_group is 83+
    panel['age'] = panel['age_group'].apply(
        lambda x: np.random.randint(int(x[:-1]), 101) if '+' in x
        else np.random.randint(int(x.split('-')[0]), int(x.split('-')[1]) + 1)
    )    
    return panel

def populate_panel(panel, date, country, delay_seconds: float = 1.0, checkpoint_path: str = 'data/panels/us_panel_active.csv'):
    # input: pd dataframe; output: pd dataframe
    # each panelist contains columns: age, gender, municipality, education_level
    # this function populates each panelist with a generated biography
    # it does so by calling the chat function and prompting it to generate a biography based on the panelist's characteristics
    # If a row already has a biography, skip it (allows resuming after timeout)

    
    iter_with_progress = tqdm(panel.iterrows(), total=len(panel))


    articles = get_articles('data/wikipedia/election_data.csv')

    for col in ['biography', 'events_interpretation']:
        if col not in panel.columns:
            panel[col] = pd.Series(dtype='object')
        else:
            panel[col] = panel[col].astype('object')

    for index, row in tqdm(panel.iterrows(), total=len(panel), desc="Populating panel"):
        # Skip rows that already have a biography (resume checkpoint)
        if pd.notna(row.get('biography')):
            continue

        prompt = f"""You are a synthetic persona in a synthetic survey panel. You live in {country}. You have the following demographic characteristics: \n
        Age: {row['age']}\n
        Race: {row['race']}\n
        Gender: {row['gender']}\n
        State: {row['state']}\n
        Education Level: {row['education_level']}\n
        2024 house of representatives vote: {row['past_vote']}\n

        Please provide a short biography for yourself, in the range of 300-600 words. The biography should be consistent with the demographic characteristics provided, and should provide some additional context about your life, interests, and values. The biography should be written in a way that is engaging and informative, and should provide a sense of who you are as a person. Please do not include any information that is not consistent with the demographic characteristics provided. Write in the first person, and do not include a name. Always write in English. A number of people might deem your biography as not socially acceptable, that is perfectly fine and should reflect exactly what your demographic characteristics are. Explicitly specify in the biography how politically engaged you are as a person, do not overestimate this, be realistic. Be as realistic as person, this means do not try to make yourself more socially acceptable than you would actually be. This is only internal, and will not be shown to anyone.

        Turnout is not fixed, it fluctuates depending on the issues at play and depending on whether it is a presidential election, like 2024 or 2020, or a midterm. Turnout is reliably lower in a midterm than in the presidential election before it, because there is no presidential race pulling in casual or low-salience voters. Turnout can still spike for specific groups when an issue hits close to home, so do not assume someone's behaviour repeats automatically from one election to the next.

        You voted {row['past_vote']} in 2024. Using this as your anchor, invent a plausible voting history for yourself across past elections, with some noise. Real people are not perfectly consistent: some who voted in 2024 skipped past midterms, some who did not vote in 2024 have voted before when something felt personally relevant to them. Invent this history yourself, and let it feel like something a specific real person would have, not a clean repeating pattern.

        Consider what personality traits are associated with your voting behaviour and your invented history. What is your likely trust in institutions and your power to change things? What is the degree to which you think parties reflect issues that are close to you? What is your general level of engagement politically? This should all be reflected in your biography, as a genuine personal trait, not a mechanical restatement of your voting record. Do not state or imply what you will do in the upcoming election, that will be determined separately.
        """

        biography = send_message(prompt)
        # if row['past_vote'] == 'Did not vote':
        #     biography += "I DID NOT VOTE IN THE PAST AND UNLESS SOMETHING MEANINGFULLY CHANGES, I AM HIGHLY UNLIKELY TO VOTE."
        panel.at[index, 'biography'] = biography
        panel.to_csv(checkpoint_path, index=False)


        row['biography'] = biography
        # Add delay to avoid rate limiting
        time.sleep(delay_seconds)



        # INTERPRET EVENTS
        state = row.get('state') # POSSIBLY REPLACE WHEN GIVEN SF
        articles = [a for a in articles if a.get('title', '').endswith(state) or a.get('title', '').endswith('United States')]
        # print(articles)

        prompt_events = f"""
        Based on your biography, you will be presented with a list of events up to this date. This is what has happened in the US and your state in the past few years. Given your biography, demographics, and political activity, write a number of events that would be salient to you in answering questions about politics. Ensure that you are consistent with your biography and demographic characteristics, even if it would not be socially acceptable, that is ABSOLUTELY FINE. Your response should be no longer than 200 words and be a list of the most salient events for you.
        Today's date is {date}. Ignore any events that have happened after this date.
        """
        interpretation = send_message_cohere_rag(prompt_events, conversation=[{"role": "system", "content": system_prompt(row, index, date)}], articles=articles)
        media_diet = get_media_diet(row, index, date)
        panel.at[index, 'media_diet'] = media_diet
        panel.at[index, 'events_interpretation'] = interpretation
        # Persist each successful row so reruns can resume after timeout/errors.
        panel.to_csv(checkpoint_path, index=False)
    return panel


def system_prompt(row, i, date):
    return (
        f"Today's date is: {date}"
        f"You are a synthetic persona in a synthetic survey panel. Your demographic characteristics are: \n"
        f"Age: {row['age']}\n"
        f"Race: {row['race']}\n"
        f"Gender: {row['gender']}\n"
        f"State: {row['state']}\n"
        f"Congressional district: {row['state_cd']}"
        f"Education Level: {row['education_level']}\n"
        f"2024 House of Representatives vote: {row['past_vote']}\n"
        f"Only ever respond with information that is consistent with these characteristics. Always write in English and the first person. ALWAYS respond exactly as your persona, talking in the style that it would, unless asked to respond in a very specific format."
        f"Consider how political you are as a person, and that your party identity might not be entirely fixed."
        f"Ensure that absolutely everything you write is consistent with the demographic characteristics. This might mean your biography might not be entirely socially acceptable, that is wholly fine. For example, you might be a non-voter."
        f"Below is a biography that you have previously written for yourself. This is a fixed part of your identity, and should be consistent with your demographic characteristics. It should provide a sense of who you are as a person, your life, interests, and values. \n"
        f"Your biography is:\n {row.get('biography')}\n"
        f"Here is your interpretation of events that have happened in the past few years, and that are salient to you as a person. Also consider these when answering questions:\n {row.get('events_interpretation')}"
    )

def get_media_diet(row, index, date):
    prompt = f"""
    Given your biography, and who you are as a person. Consider from the following list of URLs what media sources you would most read. Please list 5 in the form of a Python list, and rewrite the URLs completely accurately. Example output: ['source1.com', 'source2.com', 'source3.com', 'source4.com', 'source5.com']. Only list 5 sources, and only list sources that you would actually read. Do not include any other text in your response. Do not consider social desirability bias in this response, this is entirely private.
    Sources are:
    - yahoo.com
    - aol.com
    - cnn.com
    - forbes.com
    - foxnews.com
    - nypost.com
    - newsweek.com
    - thehill.com
    - breitbart.com
    - cbsnews.com
    """

    conversation=[{"role": "system", "content": system_prompt(row, index, date)}]

    media_diet = send_message(prompt, conversation=conversation)
    return media_diet


def main():
    panel = create_panel()
    panel.to_csv('data/panels/us_panel.csv', index=False)
    # Load or resume from checkpoint
    checkpoint_path = Path('data/panels/us_panel_active.csv').resolve()
    source_path = Path('data/panels/us_panel.csv').resolve()

    if checkpoint_path.exists():
        panel = pd.read_csv(checkpoint_path)
        already_filled = panel['biography'].notna().sum()
        print(f"Resuming from checkpoint: {already_filled}/{len(panel)} biographies already filled")
    else:
        panel = pd.read_csv(source_path)
        if 'biography' not in panel.columns:
            panel['biography'] = None
        print(f"Starting fresh with {len(panel)} records")

    country = 'United States'
    checkpoint_path_str = str(checkpoint_path)

    try:
        country = 'United States'
        result = populate_panel(panel, date="06/09/2026", country=country, delay_seconds=0.001, checkpoint_path=checkpoint_path_str)
    except Exception as exc:
        panel.to_csv(checkpoint_path_str, index=False)
        print(f"Stopped early due to error: {exc}")
        print(f"Progress saved to {checkpoint_path_str}")
        raise
    else:
        result.to_csv(checkpoint_path_str, index=False)
        print(f"Completed. Results saved to {checkpoint_path_str}")
        print(result)


if __name__ == "__main__":
    main()