import pandas as pd

def load_and_clean_data(path: str) -> pd.DataFrame:
    """
    Load CSV data and handle missing values by forward-fill, then drop any remaining NaNs.
    
    Parameters:
    - path (str): Path to the CSV file
    
    Returns:
    - pd.DataFrame: Cleaned DataFrame
    """
    df = pd.read_csv(path)
    
    # Forward-fill and drop any remaining missing values
    df.fillna(method='ffill', inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    df['COIN50_return'] = df['COIN50'].pct_change()
    df.drop(columns=["COIN50"], inplace=True)
    
    return df
