import numpy as np
import pandas as pd
import holidays

def generate_features(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    """
    Generate all features for modeling from the cleaned DataFrame.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame with datetime index and 'COIN50_return'
    - country (str): Country code for holiday calculation
    
    Returns:
    - pd.DataFrame: DataFrame with added features
    """
    # Lag features
    df['COIN50_return_lag_1'] = df['COIN50_return'].shift(1)
    df['COIN50_return_lag_2'] = df['COIN50_return'].shift(2)
    df['COIN50_return_lag_3'] = df['COIN50_return'].shift(3)
    df['COIN50_return_lag_7'] = df['COIN50_return'].shift(7)
    df['COIN50_return_lag_14'] = df['COIN50_return'].shift(14)

    # Moving averages
    df['COIN50_ma_3'] = df['COIN50_return'].shift(1).rolling(3).mean()
    df['COIN50_ma_5'] = df['COIN50_return'].shift(1).rolling(5).mean()
    df['COIN50_ma_10'] = df['COIN50_return'].shift(1).rolling(10).mean()

    # Exponential moving averages
    df['COIN50_ewm_3'] = df['COIN50_return'].shift(1).ewm(span=3).mean()
    df['COIN50_ewm_5'] = df['COIN50_return'].shift(1).ewm(span=5).mean()
    df['COIN50_ewm_10'] = df['COIN50_return'].shift(1).ewm(span=10).mean()

    # Volatility
    df['COIN50_vol_3'] = df['COIN50_return'].shift(1).rolling(3).std()
    df['COIN50_vol_5'] = df['COIN50_return'].shift(1).rolling(5).std()
    df['COIN50_vol_10'] = df['COIN50_return'].shift(1).rolling(10).std()

    # Momentum
    for lag in [2, 3, 5, 7]:
        df[f'COIN50_mom_{lag}'] = df['COIN50_return'].shift(1) - df['COIN50_return'].shift(lag)

    # Rolling min/max
    df['rolling_min'] = df['COIN50_return'].rolling(window=14).min().shift(1)
    df['rolling_max'] = df['COIN50_return'].rolling(window=14).max().shift(1)

    # ATR (Approximation)
    df['ATR'] = df['rolling_max'] - df['rolling_min']

    # Stochastic Oscillator
    df['stoch_%K'] = 100 * (df['COIN50_return'].shift(1) - df['rolling_min']) / (df['rolling_max'] - df['rolling_min'] + 1e-9)
    df['stoch_%D'] = df['stoch_%K'].rolling(window=3).mean().shift(1)

    # MACD
    ema12 = df['COIN50_return'].ewm(span=12, adjust=False).mean()
    ema26 = df['COIN50_return'].ewm(span=26, adjust=False).mean()
    df['MACD'] = (ema12 - ema26).shift(1)

    # RSI
    delta = df['COIN50_return'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = (100 - (100 / (1 + rs))).shift(1)

    # Time-based features
    df['day_of_week'] = df.index.dayofweek
    df['weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['sin_day'] = np.sin(2 * np.pi * df['day_of_week'] / 7)

    # Holiday feature
    country_holidays = holidays.CountryHoliday(country)
    df['holiday'] = df.index.to_series().apply(lambda x: 1 if x in country_holidays else 0)

    # Monthly cyclic features
    df['day_of_month'] = df.index.day
    df['days_in_month'] = df.index.days_in_month
    df['sin_month'] = np.sin(2 * np.pi * df['day_of_month'] / df['days_in_month'])
    df['cos_month'] = np.cos(2 * np.pi * df['day_of_month'] / df['days_in_month'])
    df.drop(columns=['day_of_month', 'days_in_month'], inplace=True)

    # Yearly cyclic features
    df['day_of_year'] = df.index.dayofyear
    df['days_in_year'] = np.where(df.index.is_leap_year, 366, 365)
    df['sin_dayofyear'] = np.sin(2 * np.pi * df['day_of_year'] / df['days_in_year'])
    df['cos_dayofyear'] = np.cos(2 * np.pi * df['day_of_year'] / df['days_in_year'])
    df.drop(columns=['day_of_year', 'days_in_year'], inplace=True)

    # Clean
    df.dropna(inplace=True)
    return df

def split_time_series(df: pd.DataFrame):
    """
    Split the DataFrame into train, validation, and test sets using time-series aware split (no shuffling).

    Parameters:
    - df (pd.DataFrame): DataFrame after feature engineering.

    Returns:
    - (pd.DataFrame, pd.DataFrame, pd.DataFrame): train_df, val_df, test_df
    """
    total_len = len(df)
    train_end = int(total_len * 0.7)
    val_end = int(total_len * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

