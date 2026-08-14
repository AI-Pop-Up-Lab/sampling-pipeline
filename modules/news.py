"""
Download GDELT 2.0 GKG records for a date range and source domain.

Example:
    from modules.news import download_weekly_news

    download_weekly_news("2025-04-28", "2025-05-04", domain=".nl")

Requirements:
    pip install requests pandas tqdm
"""

import io
import zipfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

MASTERLIST_URLS = [
    "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt",
    "http://data.gdeltproject.org/gdeltv2/masterfilelist-translation.txt",
]
DEFAULT_MAX_WORKERS = 4

# ── GKG column names (27 columns, tab-separated, no header) ───────────────────
GKG_COLUMNS = [
    "GKGRECORDID", "DATE", "SourceCollectionIdentifier", "SourceCommonName",
    "DocumentIdentifier", "Counts", "V2Counts", "Themes", "V2Themes",
    "Locations", "V2Locations", "Persons", "V2Persons", "Organizations",
    "V2Organizations", "V2Tone", "Dates", "GCAM", "SharingImage",
    "RelatedImages", "SocialImageEmbeds", "SocialVideoEmbeds", "Quotations",
    "AllNames", "Amounts", "TranslationInfo", "Extras",
]

KEEP_COLUMNS = [
    "GKGRECORDID", "DATE", "SourceCommonName", "DocumentIdentifier",
    "V2Themes", "V2Locations", "V2Persons", "V2Organizations",
    "V2Tone", "Quotations", "SharingImage",
]


def _coerce_datetime(value: datetime | date | str) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    return datetime.fromisoformat(value)


def _normalize_domain(domain: str) -> str:
    normalized = domain.strip().lower()
    if not normalized:
        raise ValueError("domain must be a non-empty string")
    if not normalized.startswith("."):
        normalized = f".{normalized}"
    return normalized


def _output_path(start: datetime, end: datetime, domain: str, output_dir: str | Path | None) -> Path:
    safe_domain = domain.lstrip(".").replace(".", "_")
    filename = (
        f"gdelt_gkg_{safe_domain}_sources_"
        f"{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}.csv"
    )
    base_dir = Path(output_dir) if output_dir is not None else Path("data/gdelt")
    return base_dir / filename


# ── Step 1: Collect GKG file URLs for the date range ──────────────────────────
def get_gkg_urls(
    start: datetime,
    end: datetime,
    masterlist_urls: list[str] | None = None,
) -> list[str]:
    urls: set[str] = set()
    end_inclusive = end + timedelta(days=1)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; gdelt-downloader/1.0)"}
    print(f"Filtering for: start={start} end_inclusive={end_inclusive}")

    for master_url in (masterlist_urls or MASTERLIST_URLS):
        print(f"Fetching master list: {master_url}")
        try:
            resp = requests.get(master_url, timeout=120, headers=headers)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"Failed to fetch {master_url}: {e}")
            continue

        print(f"  Status: {resp.status_code} | Content length: {len(resp.content):,} bytes")
        text = resp.content.decode("utf-8", errors="replace")
        lines = text.splitlines()
        print(f"  Parsed {len(lines):,} lines")

        gkg_line_count = 0
        matched_count = 0
        parsed_dates = []

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            url = parts[-1]
            if not url.lower().endswith(".gkg.csv.zip"):
                continue
            gkg_line_count += 1

            fname = url.rsplit("/", 1)[-1]
            try:
                file_dt = datetime.strptime(fname[:14], "%Y%m%d%H%M%S")
            except ValueError:
                continue
            parsed_dates.append(file_dt)

            if start <= file_dt < end_inclusive:
                urls.add(url)
                matched_count += 1

        if parsed_dates:
            print(
                f"  GKG lines: {gkg_line_count:,} | "
                f"coverage: {min(parsed_dates)} → {max(parsed_dates)} | "
                f"matched in range: {matched_count:,}"
            )
        else:
            print(f"  No .gkg.csv.zip lines parsed (candidate lines: {gkg_line_count}).")

    sorted_urls = sorted(urls)
    print(f"Found {len(sorted_urls)} total GKG files across both collections")
    return sorted_urls


# ── Step 2: Download one GKG zip, filter for  sources ──────────────────────
def download_and_filter(url: str, domain: str) -> pd.DataFrame | None:
    domain = _normalize_domain(domain)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                with z.open(z.namelist()[0]) as f:
                    df = pd.read_csv(
                        f, sep="\t", header=None,
                        names=GKG_COLUMNS, dtype=str,
                        low_memory=False, on_bad_lines="skip",
                    )

            # Keep rows where the source domain ends with the requested suffix.
            mask = df["SourceCommonName"].fillna("").str.lower().str.endswith(domain)
            filtered = df.loc[mask, [c for c in KEEP_COLUMNS if c in df.columns]]
            return filtered if not filtered.empty else None

        except Exception as e:
            if attempt == 2:
                print(f"  ✗ {url.split('/')[-1]} — {e}")
            time.sleep(0.5 ** attempt)
    return None


# ── Step 3: Parse V2Tone into named numeric columns ───────────────────────────
def parse_tone(df: pd.DataFrame) -> pd.DataFrame:
    if "V2Tone" not in df.columns:
        return df
    tone_parts = df["V2Tone"].str.split(",", expand=True)
    labels = ["tone", "tone_positive", "tone_negative",
              "tone_polarity", "tone_activity", "tone_selfref", "tone_wordcount"]
    for i, label in enumerate(labels):
        if i < tone_parts.shape[1]:
            df[label] = pd.to_numeric(tone_parts[i], errors="coerce")
    return df


def download_weekly_news(
    start_date: datetime | date | str,
    end_date: datetime | date | str,
    domain: str = ".com",
    output_file: str | Path | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    masterlist_urls: list[str] | None = None,
    save_csv: bool = True,
) -> pd.DataFrame | None:
    start = _coerce_datetime(start_date)
    end = _coerce_datetime(end_date)
    normalized_domain = _normalize_domain(domain)
    output_path = Path(output_file) if output_file is not None else _output_path(start, end, normalized_domain, None)

    t0 = time.time()
    urls = get_gkg_urls(start, end, masterlist_urls=masterlist_urls)

    if not urls:
        print("No GKG files found for the given date range.")
        return None

    results = []
    print(f"Downloading and filtering {len(urls)} files ({max_workers} threads)...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_and_filter, u, normalized_domain): u for u in urls}
        for future in tqdm(as_completed(futures), total=len(futures), unit="file"):
            df = future.result()
            if df is not None:
                results.append(df)

    if not results:
        print(f"No {normalized_domain} source records found.")
        return None

    combined = pd.concat(results, ignore_index=True)
    combined = combined.drop_duplicates(subset="DocumentIdentifier", keep="first")
    combined = combined.sort_values("DATE").reset_index(drop=True)
    combined = parse_tone(combined)

    if save_csv:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)

    elapsed = time.time() - t0
    print(f"\n✓ Done in {elapsed:.1f}s")
    print(f"  Unique articles  : {len(combined):,}")
    print(f"  Unique sources   : {combined['SourceCommonName'].nunique():,}")
    if save_csv:
        print(f"  Output           : {output_path}")

    print(f"\nTop 10 {normalized_domain} sources:")
    print(combined["SourceCommonName"].value_counts().head(10).to_string())

    return combined




# GET ARTICLE TEXT, TITLE AND AUTHORS 
import newspaper

def fetch_article(url: str) -> dict[str, str | None]:
    try:
        article = newspaper.Article(url)
        article.download()
        article.parse()
        return {
            "title": article.title,
            "authors": ", ".join(article.authors) if article.authors else None,
            "text": article.text,
        }
    except Exception as e:
        print(f"  ✗ Failed to fetch {url} — {e}")
        return {"title": None, "authors": None, "text": None}


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    download_weekly_news("2026-05-04", "2026-05-12", domain=".com")
    # print(fetch_article("https://www.dn.se/direkt/2026-05-07/barn-fran-13-ar-kan-overvakas-elektroniskt/"))


if __name__ == "__main__":
    main()



