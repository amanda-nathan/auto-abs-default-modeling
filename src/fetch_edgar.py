"""
Fetch ABS-EE auto loan filings from SEC EDGAR, download loan-level XML,
and parse into parquet format.
"""

import time
import logging
from pathlib import Path
from lxml import etree
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Amanda Hattaway hattawaya@gmail.com"}
EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_BASE = "https://www.sec.gov/Archives/edgar/data"
NS = {"al": "http://www.sec.gov/edgar/document/absee/autoloan/assetdata"}

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

FIELDS = [
    "assetNumber",
    "reportingPeriodBeginningDate",
    "reportingPeriodEndingDate",
    "originatorName",
    "originationDate",
    "originalLoanAmount",
    "originalLoanTerm",
    "loanMaturityDate",
    "originalInterestRatePercentage",
    "originalInterestRateTypeCode",
    "vehicleManufacturerName",
    "vehicleModelName",
    "vehicleNewUsedCode",
    "vehicleModelYear",
    "vehicleTypeCode",
    "vehicleValueAmount",
    "obligorCreditScore",
    "obligorCreditScoreType",
    "coObligorIndicator",
    "paymentToIncomePercentage",
    "obligorGeographicLocation",
    "remainingTermToMaturityNumber",
    "reportingPeriodBeginningLoanBalanceAmount",
    "reportingPeriodActualEndBalanceAmount",
    "reportingPeriodScheduledPaymentAmount",
    "totalActualAmountPaid",
    "actualInterestCollectedAmount",
    "actualPrincipalCollectedAmount",
    "reportingPeriodInterestRatePercentage",
    "scheduledInterestAmount",
    "scheduledPrincipalAmount",
    "currentDelinquencyStatus",
    "repossessedIndicator",
    "chargedoffPrincipalAmount",
    "recoveredAmount",
    "zeroBalanceCode",
    "primaryLoanServicerName",
    "subvented",
]


def search_filings(issuer_query, start_date="2024-01-01", end_date="2024-12-31", max_results=10):
    """Search EFTS for ABS-EE filings matching an issuer name."""
    params = {
        "q": f'"{issuer_query}"',
        "forms": "ABS-EE",
        "dateRange": "custom",
        "startdt": start_date,
        "enddt": end_date,
        "size": max_results,
        "from": 0,
    }
    resp = requests.get(EFTS_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    hits = data.get("hits", {}).get("hits", [])
    log.info("Found %d filings for '%s'", len(hits), issuer_query)

    filings = []
    for hit in hits:
        source = hit["_source"]
        filings.append({
            "adsh": source["adsh"],
            "ciks": source["ciks"],
            "display_names": source["display_names"],
            "file_date": source["file_date"],
            "period_ending": source.get("period_ending", ""),
        })
    return filings


def get_xml_url(adsh, ciks):
    """Find the EX-102 XML file URL from the filing index."""
    adsh_nodash = adsh.replace("-", "")

    # Try each CIK until we find a valid index
    for cik in ciks:
        cik_int = str(int(cik))
        index_url = f"{EDGAR_BASE}/{cik_int}/{adsh_nodash}/index.json"
        resp = requests.get(index_url, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            items = resp.json()["directory"]["item"]
            # Find the large XML file (EX-102 asset data)
            xml_files = [
                i for i in items
                if i["name"].endswith(".xml") and int(i.get("size", 0)) > 100000
            ]
            if xml_files:
                # Pick the largest XML (the loan-level data file)
                xml_file = max(xml_files, key=lambda x: int(x.get("size", 0)))
                url = f"{EDGAR_BASE}/{cik_int}/{adsh_nodash}/{xml_file['name']}"
                log.info("Found XML: %s (%s bytes)", xml_file["name"], xml_file["size"])
                return url
        time.sleep(0.2)

    return None


def download_xml(url, output_path):
    """Stream-download a large XML file."""
    log.info("Downloading %s", url)
    resp = requests.get(url, headers=HEADERS, stream=True, timeout=300)
    resp.raise_for_status()

    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    log.info("Saved %s (%.1f MB)", output_path.name, size_mb)
    return output_path


def parse_xml(xml_path):
    """Parse ABS-EE auto loan XML into a list of dicts using iterparse for memory efficiency."""
    records = []

    context = etree.iterparse(str(xml_path), events=("end",), tag=f"{{{NS['al']}}}assets")
    for _, elem in context:
        record = {}
        for field in FIELDS:
            node = elem.find(f"al:{field}", NS)
            record[field] = node.text if node is not None else None
        records.append(record)
        elem.clear()

    log.info("Parsed %d loan records from %s", len(records), xml_path.name)
    return records


def records_to_dataframe(records, filing_date, period_ending):
    """Convert parsed records to a typed DataFrame."""
    df = pd.DataFrame(records)
    df["filing_date"] = filing_date
    df["period_ending"] = period_ending

    # Convert numeric columns
    numeric_cols = [
        "originalLoanAmount", "originalLoanTerm", "originalInterestRatePercentage",
        "vehicleValueAmount", "obligorCreditScore", "paymentToIncomePercentage",
        "remainingTermToMaturityNumber", "reportingPeriodBeginningLoanBalanceAmount",
        "reportingPeriodActualEndBalanceAmount", "reportingPeriodScheduledPaymentAmount",
        "totalActualAmountPaid", "actualInterestCollectedAmount",
        "actualPrincipalCollectedAmount", "reportingPeriodInterestRatePercentage",
        "scheduledInterestAmount", "scheduledPrincipalAmount",
        "currentDelinquencyStatus", "chargedoffPrincipalAmount", "recoveredAmount",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Search for Ally Auto ABS-EE filings
    filings = search_filings("ally auto", start_date="2024-01-01", end_date="2024-12-31", max_results=5)

    if not filings:
        log.error("No filings found")
        return

    all_dfs = []
    for filing in filings[:3]:  # Process first 3 filings to start
        adsh = filing["adsh"]
        log.info("Processing filing %s (filed %s, period %s)",
                 adsh, filing["file_date"], filing["period_ending"])

        xml_url = get_xml_url(adsh, filing["ciks"])
        if not xml_url:
            log.warning("No XML found for %s, skipping", adsh)
            continue

        # Download raw XML
        xml_filename = f"{adsh}_{filing['period_ending']}.xml"
        xml_path = RAW_DIR / xml_filename

        if not xml_path.exists():
            download_xml(xml_url, xml_path)
            time.sleep(1)  # respect rate limits
        else:
            log.info("Already downloaded %s", xml_path.name)

        # Parse and convert
        records = parse_xml(xml_path)
        if records:
            df = records_to_dataframe(records, filing["file_date"], filing["period_ending"])
            all_dfs.append(df)
            log.info("DataFrame shape: %s", df.shape)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        output_path = PROCESSED_DIR / "ally_auto_loans.parquet"
        combined.to_parquet(output_path, index=False)
        log.info("Saved %d records to %s", len(combined), output_path)
        log.info("Columns: %s", list(combined.columns))
        log.info("Sample credit scores: %s", combined["obligorCreditScore"].describe())
    else:
        log.warning("No data parsed from any filings")


if __name__ == "__main__":
    main()
