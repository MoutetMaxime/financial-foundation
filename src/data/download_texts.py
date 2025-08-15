import requests
import re
from bs4 import BeautifulSoup
import pandas as pd
import time
from src.utils.log import get_logger

logger = get_logger()


BASE_URL = "https://data.sec.gov"
HEADERS = {"User-Agent": "ExampleName CompanyName example@example.com"}

def get_filings(cik, form_types, count=10):
    """Get recent filings for a given CIK."""
    try:
        cik_padded = str(cik).zfill(10)
        params = {"type": "|".join(form_types), "count": count}
        url = f"{BASE_URL}/submissions/CIK{cik_padded}.json"
        
        logger.info(f"Fetching filings from {url}")
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        
        filings = []
        for form, accession, filing_date in zip(data["filings"]["recent"]["form"],
                                                data["filings"]["recent"]["accessionNumber"],
                                                data["filings"]["recent"]["filingDate"]):
            if form in form_types:
                filings.append({
                    "accession": accession,
                    "form": form,
                    "date": filing_date
                })
        
        logger.info(f"Found {len(filings)} filings")
        return filings[:count]
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching filings: {e}")
        return []
    except (KeyError, ValueError) as e:
        logger.error(f"Error parsing response: {e}")
        return []

def get_filing_fulltext_url(cik, accession_number):
    """Get the full text URL for a filing."""
    cik_str = str(cik).lstrip("0")
    # The SEC URL format is: /Archives/edgar/data/{cik}/{accession_no_dashes}/{accession_number}.txt
    # where accession_no_dashes is the accession number without dashes for the directory
    # but the filename should be the original accession number
    accession_no_dashes = accession_number.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik_str}/{accession_no_dashes}/{accession_number}.txt"


def extract_mda_section(html_text, form_type):
    """Extract the Management Discussion and Analysis section from filing text."""
    try:
        # Extract the HTML inside the filing text
        soup = BeautifulSoup(html_text, "lxml")
        text = soup.get_text(separator="\n")

        if form_type == "10-Q":
            # For 10-Q, look for Item 2 (MD&A)
            start_pattern = re.compile(r"item\s+2\.*\s*management['']?s?\s*discussion\s+and\s+analysis", re.I | re.M)
            end_pattern = re.compile(r"item\s+3\.*|item\s+4\.*", re.I | re.M)
        else:  # 10-K
            # For 10-K, look for Item 7 (MD&A)
            start_pattern = re.compile(r"item\s+7\.*\s*management['']?s?\s*discussion\s+and\s+analysis", re.I | re.M)
            end_pattern = re.compile(r"item\s+7a\.*|item\s+8\.*", re.I | re.M)

        start_match = start_pattern.search(text)
        if not start_match:
            logger.warning(f"Could not find MD&A start pattern for {form_type}")
            return None

        end_match = end_pattern.search(text, start_match.end())
        if not end_match:
            section_text = text[start_match.end():]
        else:
            section_text = text[start_match.end():end_match.start()]

        # Clean up whitespace
        section_text = re.sub(r"\n\s*\n", "\n\n", section_text)
        section_text = re.sub(r"\s+", " ", section_text)  # Replace multiple spaces with single space
        section_text = section_text.strip()

        if len(section_text) < 100:  # Too short, probably didn't extract correctly
            logger.warning(f"Extracted MD&A section seems too short ({len(section_text)} chars)")
            return None

        return section_text
    
    except Exception as e:
        logger.error(f"Error extracting MD&A section: {e}")
        return None


def download_filing_text(cik, accession_number, form_type):
    """Download and extract MD&A section from a filing."""
    try:
        fulltext_url = get_filing_fulltext_url(cik, accession_number)
        logger.debug(fulltext_url)
        logger.info(f"Downloading filing from {fulltext_url}")
        
        resp = requests.get(fulltext_url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        
        mda_text = extract_mda_section(resp.text, form_type)
        
        return {
            "accession": accession_number,
            "form": form_type,
            "mda": mda_text if mda_text else "",
            "success": mda_text is not None
        }
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading filing {accession_number}: {e}")
        return {
            "accession": accession_number,
            "form": form_type,
            "mda": "",
            "success": False,
            "error": str(e)
        }
    except Exception as e:
        logger.error(f"Unexpected error processing filing {accession_number}: {e}")
        return {
            "accession": accession_number,
            "form": form_type,
            "mda": "",
            "success": False,
            "error": str(e)
        }


if __name__ == "__main__":
    # Example: Amazon CIK
    cik = "0001018724"
    form_types = ["10-K", "10-Q"]
    count = 5  # Reduced count for testing
    
    logger.info(f"Starting download for CIK {cik}")
    
    # Get filings
    filings = get_filings(cik, form_types, count=count)
    
    if not filings:
        logger.error("No filings found. Exiting.")
        exit(1)
    
    output = []
    for i, filing in enumerate(filings, 1):
        logger.info(f"Processing filing {i}/{len(filings)}: {filing['form']} from {filing['date']}")
        
        result = download_filing_text(cik, filing["accession"], filing["form"])
        logger.debug(result)
        result["date"] = filing["date"]
        
        output.append(result)
        
        # Add delay to be respectful to SEC servers
        if i < len(filings):
            time.sleep(1)
    
    # Create DataFrame and save results
    df = pd.DataFrame(output)
    
    # Save successful extractions
    successful_df = df[df["success"] == True].copy()
    if not successful_df.empty:
        successful_df = successful_df[["accession", "form", "date", "mda"]]
        successful_df.to_csv("mda_sections_successful.csv", index=False)
        logger.info(f"Saved {len(successful_df)} successful extractions to mda_sections_successful.csv")
    
    # Save all results including failures
    df.to_csv("mda_sections_all.csv", index=False)
    logger.info(f"Saved all results to mda_sections_all.csv")
    
    # Print summary
    successful_count = df["success"].sum()
    total_count = len(df)
    logger.info(f"Successfully extracted {successful_count}/{total_count} MD&A sections")
    
    if not successful_df.empty:
        print("\nSuccessful extractions:")
        print(successful_df[["accession", "form", "date"]].head())
    else:
        print("No MD&A sections were successfully extracted.")
