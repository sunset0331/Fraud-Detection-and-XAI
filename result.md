# Model Performance & Analysis Report

This report summarizes the benchmarking phase of the XAI-Fraud-Guard pipeline. The models were evaluated on a highly imbalanced dataset where fraud represents approximately 0.17% of all transactions.

## 📊 Performance Comparison

| Model Architecture | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| **Isolation Forest** | **0.941** | **0.376** | **0.538** |
| **One-Class SVM** | 0.175 | 0.353 | 0.234 |

---

## 🔍 Technical Analysis

### 1. The Isolation Forest Advantage
Isolation Forest emerged as the superior model. A **Precision of 0.941** indicates that when the model flags a transaction as fraud, it is correct over 94% of the time. This is critical in financial systems to minimize "Customer Friction" (denying legitimate transactions).



### 2. The One-Class SVM Trade-off
While the SVM achieved a similar Recall to the Isolation Forest, its Precision was significantly lower (0.175). This indicates a high number of **False Positives**. In a real-world scenario, this would result in an overwhelmed fraud investigation team.

### 3. Metric Justification
* **Precision:** Vital for maintaining user trust by avoiding false accusations.
* **Recall:** Critical for capturing as much actual fraud as possible.
* **F1-Score:** Used as the primary ranking metric to find the optimal balance between the two.

---

## 🛠️ Interpreting the XAI Output
For every "Fraud" prediction, the pipeline generates a **SHAP (SHapley Additive exPlanations)** plot. 



**How to read the plot:**
- **Feature Importance:** Features are ranked from top to bottom based on their impact.
- **Direction:** If a feature value pushes the plot to the right, it is increasing the "Anomaly Score."
- **Color:** Red represents high values of a feature, and Blue represents low values.