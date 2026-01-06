import pandas as pd
import numpy as np
import sys
from src.data_loader import load_and_clean_data
from src.model import FraudBenchmarker
from src.explain import explain_and_save
from src.drift_detector import DriftDetector

def main():
    # 1. SETUP & DATA LOADING
    print("Initializing Fraud Detection Pipeline...")
    try:
        X, y = load_and_clean_data('data/creditcard.csv')
    except FileNotFoundError:
        print("Error: 'data/creditcard.csv' not found. Please download it using Kaggle CLI.")
        return

    # Using a subset for faster training during benchmarking
    X_train, y_train = X.head(20000), y.head(20000)
    X_test, y_test = X.iloc[20000:25000], y.iloc[20000:25000]

    # 2. MODEL BENCHMARKING
    print("\n--- Phase 1: Model Benchmarking ---")
    # Using the real fraud contamination rate (~0.17%)
    bench = FraudBenchmarker(contamination=0.0017)
    metrics = bench.train_and_eval(X_train, y_train)

    # Display Comparative Table
    print("\n" + "="*55)
    print(f"{'Model Architecture':<25} | {'Prec':<6} | {'Rec':<6} | {'F1':<6}")
    print("-" * 55)
    for name, m in metrics.items():
        print(f"{name:<25} | {m['Precision']:.3f} | {m['Recall']:.3f} | {m['F1-Score']:.3f}")
    print("="*55 + "\n")

    # 3. DATA DRIFT INITIALIZATION
    detector = DriftDetector(X_train)

    # 4. INTERACTIVE TESTING LOOP
    print("--- Phase 2: Interactive Testing & XAI ---")
    while True:
        print("\nEnter 'test' for random sample, 'csv' to batch test, or 'exit' to quit:")
        user_choice = input("> ").strip().lower()

        if user_choice == 'exit':
            break
        
        elif user_choice == 'test':
            # Pick a random sample from the test set
            sample = X_test.sample(1)
            actual_label = y_test.loc[sample.index[0]]
            print(f"\nTesting Sample Index: {sample.index[0]}")
            print(f"Actual Status: {'FRAUD' if actual_label == 1 else 'NORMAL'}")
            
            # CHECK FOR DRIFT
            drift_report = detector.check_drift(sample)
            drift_detected = any(res['drift_detected'] for res in drift_report.values())
            
            if drift_detected:
                print("DRIFT WARNING: This input follows a different distribution than training data.")

            # PREDICT USING BEST MODEL (Isolation Forest)
            model_name = "Isolation Forest"
            best_model = bench.models[model_name]
            prediction = best_model.predict(sample)[0]
            
            status = "FRAUD" if prediction == -1 else "NORMAL"
            print(f"Prediction: {status}")

            # GENERATE EXPLANATION
            print(f"Generating SHAP explanation for this {status} flag...")
            explain_and_save(best_model, model_name, sample)
            print(f"Explanation saved as shap_{model_name.replace(' ', '_')}.png")

        elif user_choice == 'csv':
            print("Batch processing 100 samples from test set...")
            batch = X_test.sample(100)
            preds = bench.models["Isolation Forest"].predict(batch)
            fraud_count = list(preds).count(-1)
            print(f"Analysis Complete: Found {fraud_count} anomalies in batch.")

    print("\n👋 Pipeline closed.")

if __name__ == "__main__":
    main()