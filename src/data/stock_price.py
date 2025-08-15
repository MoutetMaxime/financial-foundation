import os
from datetime import datetime
from typing import Optional
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from src.utils.log import get_logger
from src.models.data_models import DataPaths, StockPriceColumns
import seaborn as sns

logger = get_logger()
STCK_COLS = StockPriceColumns()


class StockPrice:
    def __init__(self, ticker: str, start_date: str, end_date: Optional[str] = None, horizon: int = 1):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime("%Y-%m-%d")
        self.horizon = horizon

        self.df = self._download_data()
        self.df = self._process_data()
        self.lag_cols = [col for col in self.df.columns if "lag" in col]
        self.feature_cols = [col for col in self.df.columns if col not in self.lag_cols + ["cls_target"] + [STCK_COLS.date]]

        self.scaler = None


    def _download_data(self) -> pd.DataFrame:
        path_in = os.path.join(DataPaths.raw_data_path, f"{self.ticker}.csv")
        if os.path.exists(path_in):
            df = pd.read_csv(path_in, skiprows=[1])
            return df
        else:
            logger.info(f"Downloading data for {self.ticker}")
            try:
                df = yf.download(self.ticker, start=self.start_date, end=self.end_date, auto_adjust=True, progress=False)
            except Exception as e:
                logger.error(f"Download failed: {e}")
                raise

            if df.empty:
                raise Exception(f"No data found for {self.ticker}")
            df.to_csv(path_in, index=True)
            df = pd.read_csv(path_in, skiprows=[1])
            return df

    def _process_data(self) -> pd.DataFrame:
        path_out = os.path.join(DataPaths.processed_data_path, f"{self.ticker}_processed.csv")
        if os.path.exists(path_out):
            df = pd.read_csv(path_out, parse_dates=[STCK_COLS.date])

            return df

        df = self.df.copy()
        df.columns = [STCK_COLS.date, STCK_COLS.close, STCK_COLS.high, STCK_COLS.low, STCK_COLS.open, STCK_COLS.volume]

        df = df.sort_values(STCK_COLS.date).reset_index(drop=True)
        df = df.ffill().bfill()

        for col in [STCK_COLS.close, STCK_COLS.open, STCK_COLS.high, STCK_COLS.low]:
            df[f"{col}_ret"] = np.log(df[col]) - np.log(df[col].shift(1))

        df[STCK_COLS.sma_5] = df[STCK_COLS.close].rolling(5).mean()
        df[STCK_COLS.sma_10] = df[STCK_COLS.close].rolling(10).mean()
        df[STCK_COLS.ema_10] = df[STCK_COLS.close].ewm(span=10, adjust=False).mean()
        df[STCK_COLS.momentum] = df[STCK_COLS.close].diff()
        df[STCK_COLS.vol] = df[STCK_COLS.close].rolling(10).std()
        df[STCK_COLS.rsi_14] = self._rsi(df[STCK_COLS.close], window=14)
        df[STCK_COLS.bb_upper] = df[STCK_COLS.close].rolling(20).mean() + 2 * df[STCK_COLS.close].rolling(20).std()
        df[STCK_COLS.bb_lower] = df[STCK_COLS.close].rolling(20).mean() - 2 * df[STCK_COLS.close].rolling(20).std()

        for lag in range(1, 6):
            for col in ["close_ret", "open_ret", "high_ret", "low_ret"]:
                df[f"{col}_lag_{lag}"] = df[col].shift(lag)

        df = df.dropna()
        df.to_csv(path_out, index=False)
        logger.info(f"Processed data saved to {path_out}")
        return df

    @staticmethod
    def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
        delta = series.diff()
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(window=window).mean()
        avg_loss = pd.Series(loss).rolling(window=window).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    def add_classification_target(self) -> None:
        df = self.df.copy()
        df["cls_target"] = df["close_ret"].shift(-self.horizon) > df["close_ret"]
        df = df.dropna()
        self.df = df

    def train_test_split(self, target_col: str,test_size: float = 0.2) -> tuple:
        df = self.df.sort_values(STCK_COLS.date).reset_index(drop=True).copy()
        train_size = int(len(df) * (1 - test_size))
        train_df = df.iloc[:train_size]
        test_df = df.iloc[train_size:]

        X_train = train_df[self.feature_cols + self.lag_cols]
        y_train = train_df[target_col]
        X_test = test_df[self.feature_cols + self.lag_cols]
        y_test = test_df[target_col]

        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame):
        self.scaler = StandardScaler()
        features = self.feature_cols + self.lag_cols
        X_train[features] = self.scaler.fit_transform(X_train[features])
        X_test[features] = self.scaler.transform(X_test[features])
        logger.info("Features scaled with StandardScaler")

        return X_train, X_test, self.scaler

    def to_sequences(self, X: pd.DataFrame, y: pd.Series, sequence_length: int = 10, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
        sequences = []
        targets = []
        data = X.values
        labels = y.values
        for i in range(0, len(data) - sequence_length, stride):
            sequences.append(data[i:i + sequence_length])
            targets.append(labels[i + sequence_length])
        return np.array(sequences), np.array(targets)

    def plot_data(self):
        plt.figure(figsize=(12, 6))
        plt.plot(self.df[STCK_COLS.date], self.df["close_ret"], label="Close Log-Return")
        plt.title(f"{self.ticker} Price")
        plt.xlabel(STCK_COLS.date)
        plt.ylabel("Log-Return")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.xticks(self.df[STCK_COLS.date][::len(self.df)//10])
        plt.legend()
        plt.show()
    
    def plot_correlation(self):
        df = self.df.drop(columns=[STCK_COLS.date])
        corr_matrix = df.corr()
        plt.figure(figsize=(12, 8))
        sns.heatmap(corr_matrix, annot=False, cmap="coolwarm", center=0)
        plt.title("Correlation Matrix")
        plt.show()
