# QUESTIONS CAN BE PASSED IN IN THE FOLLOWING FORMAT
# question = {
#     "question": "[question goes here]",
#     "options": ["option1", "option2" ... "optionN"]
# }
# This file takes the question in that format per panelist and shuffles the options; then it passes to the chat function to generate a response.
# It should be called PER-RESPONDENT such as to avoid order effect bias in the generation of the response.
# This is then appended after the system prompt.
# Questionsa re stored in the data/questions.csv file
# This function is called twice, once during the initial, requesting the LLM to provide their stream of thought.
# The second time it is called after the LLM has provided their stream of thought, and the question is passed in again to generate a final response. 
# control this by initial=True for initial call and false for second call.

from ast import literal_eval
from pathlib import Path
import random
import pandas as pd


# US midterm question is specified from CES: CC24_367, find it here: https://cooperativeelectionstudy.shinyapps.io/ccsearch/


import ast

def to_list(val):
    """Convert cell to a Python list if possible."""
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        # Try to parse "['A', 'B']" style strings
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            # fall back: treat the whole string as one candidate
            return [val]
    return []


def choose_candidate(cand_list, incumbent):
    """
    If incumbent is in cand_list, return incumbent.
    Otherwise, return a random candidate from cand_list.
    """
    cand_list = to_list(cand_list)
    if not isinstance(cand_list, list) or not cand_list:
        return None

    if isinstance(incumbent, str):
        inc_lower = incumbent.lower()
        for c in cand_list:
            c_str = str(c)
            if inc_lower == c_str.lower() or inc_lower in c_str.lower():
                return c

    # incumbent not found → pick random
    return random.choice(cand_list)

def build_options(candidates_row):
    inc = candidates_row.get("Incumbent")
    dem_list = candidates_row["Democratic_Candidates"]   # this should already be a list
    rep_list = candidates_row["Republican_Candidates"]
    ind_list = candidates_row["Independent_ThirdParty"]
    dem_candidate = choose_candidate(dem_list, inc)
    rep_candidate = choose_candidate(rep_list, inc)

    options = [
        *([f"{dem_candidate} (Democratic Party)"] if dem_candidate else []),
        *([f"{rep_candidate} (Republican Party)"] if rep_candidate else []),
        *[
            f"{cand['name']} ({cand['party']} Party)"
            for cand in (ind_list if isinstance(ind_list, list) else [])
        ],
    ]
    return options

def generate_question(question_id, initial, district):
    questions_path = Path(__file__).resolve().parents[1] / 'data' / 'questions.csv'
    questions_df = pd.read_csv(questions_path)
    candidate_df = pd.read_csv('data/wikipedia/house_candidates.csv')
    question_rows = questions_df[questions_df['id'] == question_id]

    if question_rows.empty:
        raise ValueError(f'Unknown question id: {question_id}')

    question_row = question_rows.iloc[0]
    question = question_row['question']
    candidates_row = candidate_df[candidate_df["District"] == district]
    if candidates_row.empty:
        print("No candidates row for", district)
        options = []
    else:
        # Take the first matching row
        row = candidates_row.iloc[0]

        inc = row.get("Incumbent")  # scalar (string or NaN)
        dem_list = row.get("Democratic_Candidates")          # should be list or NaN
        rep_list = row.get("Republican_Candidates")          # list or NaN
        ind_list = to_list(row.get("Independent_ThirdParty"))      # list of dicts or NaN

    dem_candidate = choose_candidate(dem_list, inc)
    print(dem_candidate)
    rep_candidate = choose_candidate(rep_list, inc)

    dem_candidate = choose_candidate(dem_list, inc)
    rep_candidate = choose_candidate(rep_list, inc)

    options = [
        *([f"{dem_candidate} (Democratic Party)"] if dem_candidate else []),
        *([f"{rep_candidate} (Republican Party)"] if rep_candidate else []),
        *[
            f"{cand['name']} ({cand['party']} Party)"
            for cand in (ind_list if isinstance(ind_list, list) else [])
        ],
    ]

    print("dem_list:", dem_list, type(dem_list))
    print("inc:", inc, type(inc))
    print("options:", options)

    random.shuffle(options)

    formatted_options = '\n'.join(f'{index + 1}. {option}' for index, option in enumerate(options))
    if not initial:
        return (
            f'{question}\n \n'
            'I will now repeat the question. Consider all your previous thought processes and potentially any additional context. These might have changed your mind, or not. The options are below. Only respond with the exact format of the option you choose, do not include any other text. Do not include the number of the response. You must include a response. Do not include any styling for the response (e.g. bold). In this final response, consider all previous chats, as well as any additional context that has been provided.\n'
            f'{formatted_options}'
        )
    if initial:
        return (
            f'{question}\n \n'
            'The options are below. Do not provide an answer right now. Interpret the question, provide your reasoning in understanding what is meant by the question and what kind of information you need to answer this. Fully embody the person you are representing, for example, their political reasoning might not be entirely sound or complicated, that is okay. You may be provided with more information later, and thus consider this as your initial thoughts on the question. Not a final judgement. Consider what options you are seriously thinking about, which ones you might be immediately discarding, what it would take to swing your mind one way or another. This should be in the range of 300-600 words. Express the thoughts in the first person. In addition, you should consider very seriously whether you would vote at all, many people did not make it to the polls last time around. The options are: \n'
            f'{formatted_options}'
        )

def generate_turnout_question(state):
    return (
        f"If the general election for U.S. House of Representatives in your state of {state} was held today, would you choose NOT to vote? Consider all of your previous thoughts and background, and any additional context that has been provided. It is perfectly, absolutely fine to respond with either option. You may also consider your own personal circumstances, such as health, work, or family obligations. You may also consider the candidates and their positions on issues that matter to you. A lot of people did not manage to turnout last time."
        "Please answer with 'Yes' or 'No'."
    )

if __name__ == '__main__':
    print(generate_question('us_midterms_1', True, 'NY-12'))
