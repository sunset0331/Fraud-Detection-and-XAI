# XAI-Fraud-Guard: Explainable Anomaly Detection

**An explainable ML pipeline using Isolation Forest and One-Class SVM to detect and interpret fraudulent credit card transactions.**

---

## 🚀 Overview
In financial fraud, knowing *why* a transaction was flagged is as important as the flag itself. This project implements an unsupervised machine learning pipeline to detect anomalies in credit card data and uses **Explainable AI (XAI)** to provide transparency for every decision.

## 🛠️ Key Features
* **Dual-Model Benchmarking:** Compares the industry-standard **Isolation Forest** with **One-Class SVM**.
* **Explainable AI (XAI):** Integrated with **SHAP** to provide "Reason Codes" for fraud flags.
* **Production Monitoring:** Implements a **Drift Detector** (Kolmogorov-Smirnov test) to alert if incoming data distribution shifts away from training patterns.
* **Modular Architecture:** Organized into a professional `src/` structure with a central `main.py` controller.
* **Interactive CLI:** A live terminal interface to test random samples or batch-process transactions.

## 📂 Project Structure
```text
Fraud-Detection-XAI/
├── src/
│   ├── data_loader.py    # Scaling & preprocessing
│   ├── model.py           # Isolation Forest & SVM logic
│   ├── explain.py         # SHAP visualization generation
│   └── drift_detector.py  # Statistical drift monitoring
├── tests/                 # Pytest unit tests
├── main.py                # Pipeline entry point & interactive CLI
└── requirements.txt       # Dependencies (Pandas, Scikit-Learn, SHAP, etc.)