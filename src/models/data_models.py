from dataclasses import dataclass

@dataclass
class DataPaths:
    raw_data_path: str = "/Users/maximemoutet/Documents/nvidia_stock/data/raw"
    processed_data_path: str = "/Users/maximemoutet/Documents/nvidia_stock/data/processed"


@dataclass
class TickerData:
    NVDA: str = "NVDA"
    TSLA: str = "TSLA"
    AAPL: str = "AAPL"
    GOOGL: str = "GOOGL"
    MSFT: str = "MSFT"
    AMZN: str = "AMZN"
    META: str = "META"
    NFLX: str = "NFLX"

@dataclass
class StockPriceColumns:
    date: str = "date"
    close: str = "close"
    open: str = "open"
    high: str = "high"
    low: str = "low"
    volume: str = "volume"
    sma_5: str = "sma_5"
    sma_10: str = "sma_10"
    ema_10: str = "ema_10"
    momentum: str = "momentum"
    vol: str = "volatility"
    rsi_14: str = "rsi_14"
    bb_upper: str = "bb_uper"
    bb_lower: str = "bb_lower"

