
import wikipediaapi
import pandas as pd
from tqdm import tqdm

us_states = [
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming"
]

def get_national_text(year):
    wiki = wikipediaapi.Wikipedia(
        language="en",
        user_agent="Election pollster",
        timeout=30
    )

    page = wiki.page(f"{year} in the United States")

    if not page.exists():
        return None  # or []

    print("Page found.")

    return page.text.splitlines()

def get_state_text(state, year):
    wiki = wikipediaapi.Wikipedia(
            language="en",
            user_agent="Election pollster",
            timeout=30
        )
    page = wiki.page(f"{year} in {state}")

    if not page.exists():
        return None  # or []

    # print("Page found.")

    return page.text

# print(get_national_text(2026))
# print(get_state_text("California", 2026))

def retrieve_all_data(years):
    # saves all the data in a dataframe, and also writes it into a large file in data/wikipedia
    data = []
    for year in years:
        national_text = get_national_text(year)
        if national_text is not None:
            data.append({
                "year": year,
                "state": "National",
                "text": "\n".join(national_text)
            })
        
        for state in tqdm(us_states, desc=f"States ({year})", leave=False, unit="state"):
            state_text = get_state_text(state, year)
            if state_text is not None:
                data.append({
                    "year": year,
                    "state": state,
                    "text": state_text
                })
        # dump to CSV
    return pd.DataFrame(data)

df = retrieve_all_data(range(2024, 2026+1))
df.to_csv("data/wikipedia/election_data.csv", index=False)
