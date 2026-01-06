import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath):
    # Load dataset
    df = pd.read_csv(filepath)
    
    # Scale 'Amount' and 'Time'
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
    
    # Drop original unscaled columns
    df.drop(['Time', 'Amount'], axis=1, inplace=True)
    
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    return X, y