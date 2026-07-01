"""
Download all GDELT 2.0 GKG records mentioning the Netherlands for a given week.

The GKG (Global Knowledge Graph) is richer than the Events table:
  - Themes (e.g. ECON_TRADE, ENV_CLIMATECHANGE, HEALTH_PANDEMIC, ...)
  - Named persons and organisations
  - Tone score (positive/negative sentiment)
  - Quotations extracted from the article
  - Source URL for every processed article

Filtering: rows where V2Locations contains the Netherlands FIPS code "NL".

Requirements:
    pip install requests pandas tqdm

Usage:
    Set START_DATE and END_DATE, then run.
    Output: gdelt_gkg_netherlands_<start>_<end>.csv
"""

import io
import zipfile
import requests
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import time

# ── Configuration ──────────────────────────────────────────────────────────────
START_DATE  = datetime(2025, 4, 28)   # inclusive
END_DATE    = datetime(2025, 5,  4)   # inclusive
MAX_WORKERS = 8
OUTPUT_FILE = (
    f"gdelt_gkg_united_states_"
    f"{START_DATE.strftime('%Y%m%d')}_{END_DATE.strftime('%Y%m%d')}.csv"
)

MASTERLIST_URL = "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"

# GDELT uses FIPS country codes in V2Locations, not ISO.
# Netherlands = "NL" in FIPS.
NL_FIPS = "#US#"

# ── GKG column names (27 tab-separated columns, no header in file) ─────────────
GKG_COLUMNS = [
    "GKGRECORDID",
    "DATE",
    "SourceCollectionIdentifier",
    "SourceCommonName",
    "DocumentIdentifier",       # article URL
    "Counts",
    "V2Counts",
    "Themes",
    "V2Themes",                 # semicolon-separated theme codes
    "Locations",
    "V2Locations",              # contains country codes, used for NL filter
    "Persons",
    "V2Persons",
    "Organizations",
    "V2Organizations",
    "V2Tone",                   # comma-separated: tone, pos, neg, polarity, ...
    "Dates",
    "GCAM",
    "SharingImage",
    "RelatedImages",
    "SocialImageEmbeds",
    "SocialVideoEmbeds",
    "Quotations",
    "AllNames",
    "Amounts",
    "TranslationInfo",
    "Extras",
]

# Columns to keep in the output (drop the heavy/rarely-used ones)
KEEP_COLUMNS = [
    "GKGRECORDID",
    "DATE",
    "SourceCommonName",
    "DocumentIdentifier",
    "V2Themes",
    "V2Locations",
    "V2Persons",
    "V2Organizations",
    "V2Tone",
    "Quotations",
    "SharingImage",
]


# ── Step 1: Fetch master file list and collect GKG URLs for the date range ─────
def get_gkg_urls(start: datetime, end: datetime) -> list[str]:
    print("Fetching master file list...")
    resp = requests.get(MASTERLIST_URL, timeout=60)
    resp.raise_for_status()

    end_inclusive = end + timedelta(days=1)
    urls = []

    for line in resp.text.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        url = parts[2]
        if not url.endswith(".gkg.csv.zip"):
            continue
        fname = url.split("/")[-1]
        try:
            file_dt = datetime.strptime(fname[:14], "%Y%m%d%H%M%S")
        except ValueError:
            continue
        if start <= file_dt < end_inclusive:
            urls.append(url)

    print(f"Found {len(urls)} GKG files for {start.date()} → {end.date()}")
    return urls


# ── Step 2: Download one GKG zip, parse, filter for NL ────────────────────────
def download_and_filter(url: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                with z.open(z.namelist()[0]) as f:
                    df = pd.read_csv(
                        f,
                        sep="\t",
                        header=None,
                        names=GKG_COLUMNS,
                        dtype=str,
                        low_memory=False,
                        on_bad_lines="skip",
                    )

            # Filter: keep rows where V2Locations mentions the Netherlands
            mask = df["V2Locations"].fillna("").str.contains(NL_FIPS, regex=False)
            filtered = df.loc[mask, [c for c in KEEP_COLUMNS if c in df.columns]]
            return filtered if not filtered.empty else None

        except Exception as e:
            if attempt == 2:
                print(f"  ✗ Failed: {url.split('/')[-1]} — {e}")
            time.sleep(2 ** attempt)
    return None


# ── Step 3: Parse tone into readable columns ───────────────────────────────────
def parse_tone(df: pd.DataFrame) -> pd.DataFrame:
    """
    V2Tone format: tone,positive,negative,polarity,activity_ref_density,self_ref_density,wordcount
    Split into named columns for convenience.
    """
    tone_parts = df["V2Tone"].str.split(",", expand=True)
    tone_labels = ["tone", "tone_positive", "tone_negative",
                   "tone_polarity", "tone_activity", "tone_selfref", "tone_wordcount"]
    for i, label in enumerate(tone_labels):
        if i < tone_parts.shape[1]:
            df[label] = pd.to_numeric(tone_parts[i], errors="coerce")
    return df


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    urls = get_gkg_urls(START_DATE, END_DATE)

    if not urls:
        print("No GKG files found for the given date range.")
        return

    results = []
    print(f"Downloading and filtering {len(urls)} files ({MAX_WORKERS} threads)...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_and_filter, url): url for url in urls}
        for future in tqdm(as_completed(futures), total=len(futures), unit="file"):
            df = future.result()
            if df is not None:
                results.append(df)

    if not results:
        print("No United States GKG records found.")
        return

    combined = pd.concat(results, ignore_index=True)
    combined = combined.sort_values("DATE").reset_index(drop=True)
    combined = parse_tone(combined)
    combined.to_csv(f"data/gdelt/{OUTPUT_FILE}", index=False)

    elapsed = time.time() - t0
    print(f"\n✓ Done in {elapsed:.1f}s")
    print(f"  NL GKG records : {len(combined):,}")
    print(f"  Unique sources : {combined['DocumentIdentifier'].nunique():,}")
    print(f"  Output file    : {OUTPUT_FILE}")

    # Quick preview
    preview = ["DATE", "SourceCommonName", "DocumentIdentifier",
               "V2Themes", "tone", "V2Persons", "V2Organizations"]
    cols = [c for c in preview if c in combined.columns]
    print("\nSample rows:")
    pd.set_option("display.max_colwidth", 60)
    print(combined[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
