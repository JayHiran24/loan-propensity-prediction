# Dataset Information

This project uses the **Universal Bank Personal Loan** tabular classification dataset (`Customer_Financial_Info.csv`, 5,000 rows x 14 columns).

## Redistribution Notice

Because this dataset was provided as an academic coursework file without an explicit open-source redistribution license, the raw CSV is not committed to this repository.

## How to Obtain the Data

1. Download the standard **Bank Loan Modelling / Universal Bank Personal Loan** dataset (`5,000` customer records, `14` columns) from Kaggle (e.g. *Personal Loan Modeling* / *UniversalBank.csv*) or place your local `Customer_Financial_Info.csv` inside `data/`.
2. Ensure the column names match:
   - `Customer_ID`, `Age`, `Years_Experience`, `Annual_Income`, `ZIP_Code`, `Family_size`, `Avg_Spending`, `Education_Level`, `Mortgage`, `Has_Consumer_Loan` (target: `0`/`1`), `Has_Securities_Account`, `Has_CD_Account`, `Uses_Online_Banking`, `Has_CreditCard`.
3. Run:
   ```bash
   python src/train_evaluate.py --data-path data/Customer_Financial_Info.csv
   ```
