import os
import yfinance as yf
from typing import Optional
from datetime import datetime

from src.models.data_models import DataPaths
from src.utils.log import get_logger

logger = get_logger()


def download_prices(tickers: list[str], start_date: str, end_date: Optional[str] = None) -> None:
    end_date = end_date or datetime.now().strftime("%Y-%m-%d")

    try:
        df = yf.download(tickers, start=start_date, end=end_date, group_by="ticker", auto_adjust=False, progress=True)
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise

    df.to_csv(os.path.join(DataPaths.raw_data_path, "prices.csv"), index=True)
