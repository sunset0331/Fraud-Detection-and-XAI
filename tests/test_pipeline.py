import pytest
import pandas as pd
import numpy as np
from src.data_loader import load_and_clean_data

def test_data_loading():
    # Test if loader handles missing files or wrong paths
    with pytest.raises(FileNotFoundError):
        load_and_clean_data('non_existent.csv')

def test_feature_scaling():
    # Verify that the 'scaled_amount' column has a mean of approximately 0
    X, _ = load_and_clean_data('data/creditcard.csv')
    assert np.isclose(X['scaled_amount'].mean(), 0, atol=1e-1)

def test_model_output_shape():
    # Ensure the model always returns a 1D array of the same length as input
    from src.model import FraudBenchmarker
    X = pd.DataFrame(np.random.rand(10, 29))
    bench = FraudBenchmarker(contamination=0.1)
    bench.models["Isolation Forest"].fit(X)
    preds = bench.models["Isolation Forest"].predict(X)
    assert len(preds) == 10