# Easy-Visa-Prescreen-Approval-System
Machine Learning–Based Decision Support for Visa Certification

## Business Problem

The Office of Foreign Labor Certification (OFLC) processes hundreds of thousands of visa applications annually under the Immigration and Nationality Act (INA). As application volumes continue to grow, manual review of every case has become increasingly time-consuming, creating processing backlogs and operational strain.

EasyVisa was engaged to develop a machine learning–based decision-support system to help prioritize visa applications that are more likely to be certified. The goal is not to automate approvals or denials, but to assist human officers by identifying high-probability approval cases for expedited review, thereby improving throughput while maintaining regulatory oversight.

---

## Forensic Research & Key Insights

Exploratory analysis and model diagnostics revealed several important patterns:

- **Certified cases are significantly more predictable than denied cases**, indicating strong signal in applicant and employer attributes for approvals.
- **Education level, prior job experience, prevailing wage, and employer characteristics** (company size and age) consistently emerged as the most influential drivers of certification.
- **Denied cases exhibit weaker and noisier patterns**, suggesting that denials may be driven by factors not fully captured in the available data.
- Wage normalization across different pay units (hourly, monthly, yearly) was essential to extracting meaningful signal from compensation data.
- Overly complex models tended to overfit, while constrained ensembles generalized better to unseen cases.

These findings informed both feature engineering and the choice of model architecture.

---

## Modeling & Evaluation

Multiple classification models were evaluated, including ensemble methods. Gradient Boosting consistently delivered the strongest performance for identifying Certified cases, achieving:

- **Recall (Certified): ~0.87**
- **Precision (Certified): ~0.77**

This means the model successfully surfaces the majority of applicants who will ultimately be approved, while maintaining acceptable precision. Performance on Denied cases was materially lower (recall ~0.45–0.48), reinforcing the need for human oversight.

Hyperparameter tuning emphasized generalization through feature subsampling, larger leaf sizes, and conservative learning rates.

---

## Business Recommendations

- **Deploy Gradient Boosting as the primary decision-support model** for flagging likely Certified cases.
- **Retain Random Forest as a secondary, interpretable model** to support stakeholder transparency.
- **Use the model as a prioritization and ranking tool**, not as a binary decision engine.
- Implement a **human-in-the-loop workflow**, particularly for borderline or high-risk cases.
- Focus operational gains on reducing backlog by accelerating review of high-confidence approvals.

---

## Caveats & Next Steps

- Conduct **fairness and bias assessments** prior to deployment to ensure compliance and public trust.
- Retrain the model regularly to account for changing labor markets, policy updates, and economic conditions.
- Expand feature coverage to include employer history, occupation type, and prior application outcomes to improve Denied-case detection.

---

## Repository Structure

- `AIML_ML_Project_full_code_notebook.ipynb`  
  End-to-end pipeline including EDA, feature engineering, model training, hyperparameter tuning, and evaluation.

---

## Tools & Technologies

- Python
- pandas, NumPy
- scikit-learn
- Ensemble learning (Random Forest, Gradient Boosting)
- Jupyter Notebook
