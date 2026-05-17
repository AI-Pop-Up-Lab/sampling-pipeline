"""
Robust article extractor for NOS + arbitrary news URLs.
Extracts headline, full text, and metadata using trafilatura.
Saves results to CSV for batch analysis.
"""

import time
import requests
import trafilatura
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from urllib.parse import urlparse

# ── Configuration ──────────────────────────────────────────────────────────────
MAX_WORKERS = 6          # Concurrent threads (keep <=8 to avoid IP blocks)
REQUEST_TIMEOUT = 15     # Seconds per request
RATE_LIMIT = 0.8         # Seconds between requests per thread
MAX_RETRIES = 2
OUTPUT_FILE = "extracted_articles.csv"

# ── Core Extraction Function ───────────────────────────────────────────────────
def extract_article(url: str, language: str = "nl") -> dict:
    """Extract headline & content from a single URL. Returns structured dict.

    Defensive: handle cases where `trafilatura.metadata` returns None and
    include exception details in the returned `status` for easier debugging.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "nl-NL,nl;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Cache-Control": "no-cache",
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            resp.raise_for_status()
            html = resp.text

            # Extract main text
            text = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
                language=language  # Parameterized language
            )

            # Extract metadata (title/author/date) — be defensive
            try:
                meta = trafilatura.metadata(html, url=url)
            except Exception:
                meta = None

            if isinstance(meta, dict):
                headline = meta.get("title") or meta.get("headline")
                author = meta.get("author")
                date = meta.get("date")
            else:
                headline = None
                author = None
                date = None

            if text or headline:
                return {
                    "url": url,
                    "headline": headline.strip() if isinstance(headline, str) and headline else None,
                    "content": text.strip() if isinstance(text, str) and text else None,
                    "author": author,
                    "date": date,
                    "domain": urlparse(url).netloc,
                    "status": "success"
                }
            return {"url": url, "headline": None, "content": None, "status": "empty_extraction", "domain": urlparse(url).netloc}

        except requests.exceptions.HTTPError as e:
            status = f"HTTP {e.response.status_code}" if hasattr(e, "response") else str(e)
            return {"url": url, "headline": None, "content": None, "status": status, "domain": urlparse(url).netloc}
        except Exception as e:
            if attempt == MAX_RETRIES:
                return {"url": url, "headline": None, "content": None, "status": f"error: {type(e).__name__}: {e}", "domain": urlparse(url).netloc}
            time.sleep(2 ** attempt)  # Exponential backoff

# ── Batch Processor ────────────────────────────────────────────────────────────
def scrape_news(language: str, ids: list, df: pd.DataFrame) -> pd.DataFrame:
    """
    Scrapes news articles for given IDs, checking if data already exists.
    
    Args:
        language: Language code (e.g., "nl", "en"). Used for trafilatura extraction.
        ids: List of IDs to scrape. Must match IDs in df['id'].
        df: DataFrame with 'id' and 'url' columns. Will be updated with extracted data.
    
    Returns:
        Updated DataFrame with 'headline', 'content', 'author', 'date', 'domain', 'status' columns added/updated.
    """
    # Ensure the dataframe has the required columns
    if 'id' not in df.columns or 'url' not in df.columns:
        raise ValueError("DataFrame must have 'id' and 'url' columns")
    
    # Initialize data columns if they don't exist
    for col in ['headline', 'content', 'author', 'date', 'domain', 'status']:
        if col not in df.columns:
            df[col] = None
    
    # Find IDs that need scraping (those with empty status or missing data)
    ids_to_scrape = []
    for id_val in ids:
        row = df[df['id'] == id_val]
        if row.empty:
            print(f"⚠️  ID {id_val} not found in dataframe, skipping.")
            continue
        if pd.isna(row['status'].iloc[0]) or row['status'].iloc[0] is None:
            ids_to_scrape.append(id_val)
    
    if not ids_to_scrape:
        print(f"✅ All {len(ids)} IDs already have data. No scraping needed.")
        return df
    
    print(f"🔍 Scraping {len(ids_to_scrape)} articles (skipped {len(ids) - len(ids_to_scrape)} with existing data) with {MAX_WORKERS} workers...")
    
    # Get URLs for IDs that need scraping
    rows_to_scrape = df[df['id'].isin(ids_to_scrape)]
    urls_to_scrape = dict(zip(rows_to_scrape['id'], rows_to_scrape['url']))
    
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(extract_article, url, language): id_val for id_val, url in urls_to_scrape.items()}
        for future in tqdm(as_completed(futures), total=len(futures), unit="URL"):
            result = future.result()
            id_val = futures[future]
            result['id'] = id_val
            results.append(result)
            time.sleep(RATE_LIMIT)  # Polite scraping
    
    # Merge results back into the dataframe
    results_df = pd.DataFrame(results)
    for _, result_row in results_df.iterrows():
        id_val = result_row['id']
        df.loc[df['id'] == id_val, 'headline'] = result_row.get('headline')
        df.loc[df['id'] == id_val, 'content'] = result_row.get('content')
        df.loc[df['id'] == id_val, 'author'] = result_row.get('author')
        df.loc[df['id'] == id_val, 'date'] = result_row.get('date')
        df.loc[df['id'] == id_val, 'domain'] = result_row.get('domain')
        df.loc[df['id'] == id_val, 'status'] = result_row.get('status')
    
    # Summary
    success = (results_df["status"] == "success").sum()
    print(f"\n✅ Done. {success}/{len(ids_to_scrape)} successfully extracted.")
    print("\n📊 Status breakdown:")
    print(results_df["status"].value_counts().to_string())
    
    return df

# ── Example Usage ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Create a sample dataframe with id and url columns
    sample_data = {
        "id": ["article_1", "article_2", "article_3"],
        "url": [
            "https://nos.nl/nieuws/artikel/5000000/nieuwe-developement",
            "https://www.volkskrant.nl/nieuws-achtergrond/example-article~b12345/",
            "https://www.nu.nl/algemeen/6000000/example-story.html",
        ]
    }
    df = pd.DataFrame(sample_data)
    
    # Scrape articles for the given IDs in Dutch
    result_df = scrape_news(language="nl", ids=["article_1", "article_2", "article_3"], df=df)
    
    # Save the results
    result_df.to_csv("extracted_articles.csv", index=False)
    print(result_df)