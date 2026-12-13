# Hybrid Neuro-Fuzzy & Genetic Algorithm Framework for Cardiovascular Disease Prediction

A Soft Computing implementation replicating and extending the hybrid ANFIS framework by Padhy et al. (*Procedia Computer Science*, 2025) on the UCI Cleveland Heart Disease dataset (303 records, 13 features).

## Experimental Results (80:20 Stratified Split)

| Model Architecture | Input Features | Accuracy (%) | Specificity (%) | Precision (%) | Sensitivity (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline ANN** | 13 (Crisp) | 83.61 | 75.76 | 76.47 | 92.86 | 83.87 |
| **2. Neuro-Fuzzy ANN** | 39 (Gaussian Fuzzy) | **86.89** | **78.79** | **79.41** | **96.43** | **87.10** |
| **3. Proposed GA-Neuro-Fuzzy** | 17 (GA-Selected) | 83.61 | **78.79** | 78.12 | 89.29 | 83.33 |

![Results Comparison](cleveland_ga_nf_results.png)

## How to Run
```bash
pip install numpy pandas matplotlib scikit-learn
python cleveland_ga_neuro_fuzzy.py

---

### 3. Push to GitHub (Terminal Method)
1. Go to (https://github.com/new) and create a new public repository named **`Hybrid-Neuro-Fuzzy-GA-CVD-Prediction`** (leave "Add a README file" unchecked).
2. Open your VS Code terminal inside the `research` folder and run:
