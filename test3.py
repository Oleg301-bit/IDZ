import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Tuple, Dict
from itertools import islice

@dataclass(frozen=True)
class Quote:
    name: str
    timestamp: pd.Timestamp
    close_price: float

@dataclass(frozen=True)
class LogRet:
    name: str
    timestamp: pd.Timestamp
    value: float

def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna().copy()


def scale_minmax(df: pd.DataFrame) -> pd.DataFrame:
    def scale(col: pd.Series):
        mn, mx = col.min(), col.max()
        if mn == mx:
            return pd.Series(np.zeros(len(col)), index=col.index)
        return (col - mn) / (mx - mn)

    return df.apply(scale, axis=0)


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe().T



def seq_windows(seq: np.ndarray, win: int, horizon: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    limit = len(seq) - win - horizon + 1
    return [
        (seq[i:i + win], seq[i + win:i + win + horizon])
        for i in range(limit)
    ]


def dataset_univariate(values: np.ndarray, win: int, horizon: int):
    windows = seq_windows(values, win, horizon)
    if not windows:
        return np.empty((0,)), np.empty((0,))
    X, y = zip(*windows)
    return np.array(X), np.array(y)


def dataset_multivariate(df: pd.DataFrame, target: str, win: int, horizon: int):
    if target not in df.columns:
        raise ValueError(f"Column '{target}' not found.")

    mat = df.values
    idx = df.columns.get_loc(target)

    limit = len(df) - win - horizon + 1
    samples = []

    for i in range(limit):
        X_block = mat[i:i + win]
        y_block = mat[i + win:i + win + horizon, idx]
        samples.append((X_block, y_block))

    if not samples:
        return np.empty((0,)), np.empty((0,))

    X, y = zip(*samples)
    return np.array(X), np.array(y)


def stream_prices(start="2023-01-01", end="2024-01-01") -> Iterator[Quote]:
    assets = {
        "Oil": "CL=F",
        "SP500": "^GSPC",
        "DOW": "^DJI",
        "IBM": "IBM",
        "Gold": "GC=F"
    }

    print(">> Fetching streams...")
    for name, ticker in assets.items():
        frame = yf.download(ticker, start=start, end=end, progress=False)

        if frame.empty:
            continue

        close_series = frame["Close"]

        
        if isinstance(close_series, pd.DataFrame):
            close_series = close_series.iloc[:, 0]

        
        for t, price in close_series.dropna().items():
            price_value = float(price)
            yield Quote(name, t, price_value)


def stream_log_returns(price_stream: Iterable[Quote]) -> Iterator[LogRet]:
    last_seen: Dict[str, float] = {}

    for q in price_stream:
        prev = last_seen.get(q.name)
        if prev is not None:
            yield LogRet(q.name, q.timestamp, float(np.log(q.close_price / prev)))
        last_seen[q.name] = q.close_price


def logret_dataframe(log_stream: Iterable[LogRet]) -> pd.DataFrame:
    rows = [(lr.timestamp, lr.name, lr.value) for lr in log_stream]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["Date", "Asset", "LogReturn"])
    return (
        df.pivot_table(index="Date", columns="Asset", values="LogReturn")
          .sort_index()
    )


def show_first(df: pd.DataFrame, title: str, n: int = 5):
    print(f"\n=== First {n} rows ({title}) ===")
    print(df.head(n))


def plot_columns(df: pd.DataFrame, title: str, filename: str):
    plt.figure(figsize=(10, 5))
    for col in df.columns:
        plt.plot(df.index, df[col], label=col)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()


def main():
    print("\n=== REPORT ===\n")

    raw_quotes = list(stream_prices("2023-01-01", "2023-06-01"))

    df_raw = (
        pd.DataFrame([{"Date": q.timestamp, "Asset": q.name, "Close": q.close_price}
                      for q in raw_quotes])
        .pivot(index="Date", columns="Asset", values="Close")
    )

    print("Raw shape:", df_raw.shape)

  
    df_clean = drop_missing(df_raw)
    print("Clean shape:", df_clean.shape)
    show_first(df_clean, "Cleaned Data")
    plot_columns(df_clean, "Cleaned Data", "cleaned.png")

   
    df_scaled = scale_minmax(df_clean)
    show_first(df_scaled, "Scaled Data")
    plot_columns(df_scaled, "Normalized Data", "normalized.png")

    print("\nGraphs:")
    print(" - cleaned.png")
    print(" - normalized.png")

   
    print("\nStats:")
    print(stats_table(df_clean))

    first_col = df_clean.columns[0]
    arr = df_clean[first_col].to_numpy()

    Xu, yu = dataset_univariate(arr, 5, 1)
    print(f"\nUNI({first_col}) shapes:", Xu.shape, yu.shape)

    Xm, ym = dataset_multivariate(df_clean, first_col, 5, 1)
    print(f"MULTI({first_col}) shapes:", Xm.shape, ym.shape)

    print("\n=== STREAM MODE ===")
    log_stream = stream_log_returns(stream_prices("2023-06-01", "2023-07-01"))

    first_five = list(islice(log_stream, 5))
    print("First 5:")
    for item in first_five:
        print(item)

    df_log = logret_dataframe(log_stream)
    print("\nLogReturn DF:")
    print(df_log.head())


if __name__ == "__main__":
    main()
