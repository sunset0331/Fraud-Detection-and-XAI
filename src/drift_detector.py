from scipy.stats import ks_2samp
import pandas as pd

class DriftDetector:
    def __init__(self, reference_data):
        self.reference_data = reference_data

    def check_drift(self, current_data, threshold=0.05):
        drift_results = {}
        # We check drift feature by feature
        for column in self.reference_data.columns:
            stat, p_val = ks_2samp(self.reference_data[column], current_data[column])
            drift_results[column] = {
                "p_value": p_val,
                "drift_detected": p_val < threshold
            }
        return drift_results