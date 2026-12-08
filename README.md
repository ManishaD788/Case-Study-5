Case Study 05: Bias Audit of a Loan Approval Algorithm with AIF360 and SHAP
Overview
This project focuses on auditing a simulated bank loan approval algorithm for demographic bias. It uses AI Fairness 360 (AIF360) to measure and mitigate bias and SHAP to explain model predictions.

The project demonstrates that removing sensitive attributes such as gender from training data does not necessarily eliminate bias because other correlated features can act as proxies.
Objectives
- Identify historical bias in loan approval decisions.
- Measure demographic fairness using AIF360.
- Understand proxy discrimination.
- Apply Reweighing as a bias mitigation technique.
- Apply Equalized Odds Post-processing.
- Explain model predictions using SHAP.
- Compare model performance and fairness before and after mitigation.
Dataset
The project generates a synthetic dataset containing 10,000 loan applicants.

Features include:
- Income
- Credit Score
- Debt-to-Income Ratio
- Years Employed
- Number of Late Payments
- Industry Sector
- Gender (protected attribute)
- Loan Approved (target variable)
Gender is excluded from model training but retained for fairness evaluation.
Technologies Used
- Python
- Jupyter Notebook
- NumPy
- Pandas
- Scikit-learn
- AI Fairness 360 (AIF360)
- SHAP
Implementation
1. Dataset Generation

A synthetic loan application dataset is generated with deliberately introduced historical approval bias and a gender-correlated proxy feature.

2. Baseline Model

A Logistic Regression model is trained without using gender as an input feature.

Fairness is evaluated using:
- Statistical Parity Difference (SPD)
- Disparate Impact Ratio (DIR)
- Equal Opportunity Difference (EOD)
- Average Odds Difference (AOD)
3. Bias Mitigation using Reweighing

AIF360's Reweighing algorithm assigns different weights to training samples to reduce bias.

4. Equalized Odds Post-processing

AIF360's Equalized Odds Post-processing algorithm adjusts model predictions to improve fairness between privileged and unprivileged groups.

5. Model Explainability using SHAP

SHAP is used to:
- Calculate global feature importance.
- Explain individual loan predictions.
- Analyze the influence of proxy features.
- Understand how different features affect approval decisions.
Results
Baseline Model
Metric	Value
Accuracy	0.6907
SPD	-0.0428
DIR	0.8830
EOD	0.0458
AOD	0.0271

After Reweighing
Metric	Value
Accuracy	0.6863
SPD	-0.0154
DIR	0.9565
EOD	0.0572
AOD	0.0516

Equalized Odds Post-processing
Metric	Before	After
Accuracy	0.6999	0.6946
SPD	-0.0298	-0.0409
DIR	0.9147	0.8865
AOD	0.0468	0.0355

SHAP Feature Importance
Feature	Mean Absolute SHAP
Credit Score	0.6176
Number of Late Payments	0.3692
Income	0.3530
Debt-to-Income	0.3527
Years Employed	0.1518
Industry Sector	0.0266

Key Findings
- Removing gender from training features does not guarantee fairness.
- Correlated features can act as proxies for protected attributes.
- Reweighing improves demographic parity in this experiment.
- Equalized Odds Post-processing improves the Average Odds Difference.
- Fairness and accuracy can involve trade-offs.
- SHAP helps explain individual model predictions and identify influential features.
Conclusion
This case study demonstrates the importance of fairness auditing in machine learning systems. Using AIF360, different bias mitigation techniques can be applied and compared. SHAP provides additional transparency by explaining model predictions.

Fairness should be considered throughout the machine learning lifecycle, especially in sensitive applications such as loan approvals.
Limitations
- The dataset is synthetic.
- The model uses Logistic Regression.
- Fairness metrics depend on the selected dataset and protected groups.
- Results cannot be directly generalized to real-world banking systems.
References
- AI Fairness 360: https://aif360.res.ibm.com/
- AIF360 Documentation: https://aif360.readthedocs.io/
- SHAP Documentation: https://shap.readthedocs.io/
- Scikit-learn: https://scikit-learn.org/
Notebook: Case_Study_05.ipynb
