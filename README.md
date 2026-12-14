# Analysis and Prediction of Cybersecurity Incidents Using Data Analytics and Machine Learning

[Open Incident Atlas](https://cyber-incident-prediction.exoticlight64.chatgpt.site)

Compare five classifiers that estimate a country's 2024 financial loss band from annual cybersecurity complaints and losses in 2019–2023. The public version uses 117 synthetic examples, with 93 training rows and 24 test rows. It does not reproduce the dissertation's Net Crime CSV experiment or estimate the urgency of individual attacks.

## Quick start

Download the repository ZIP and extract it. Open index.html with model.js and engine.js in the same directory. Select an example, change one or more values, click Predict severity and export the comparison as CSV. The confusion matrix always uses the fixed test sample.

## Rebuild and test

Use Python 3.11 or 3.12 in a virtual environment and Node.js for the consistency tests.

```sh
python -m pip install -r requirements.txt
python train.py
node test.cjs
```

For approved aggregate data run `python train.py records.csv`. Use one row per country with 2019_Complaints, 2019_Losses and matching pairs through 2024. Use nonnegative whole complaint counts and USD losses. Training replaces model.js. This file embeds held-out inputs, so keep private builds local. Check that all four classes appear in the test sample.

## Method

The training set's 2024 loss quartiles define Low, Medium, High and Critical. The models never see 2024 inputs. Log transforms reduce skew. Linear models also scale features inside a pipeline. The five-fold training comparison uses the fixed band definitions. Test scores are based on one random split, not a prospective forecast.

The browser evaluates Decision Tree, Random Forest, Logistic Regression, Linear SVM and XGBoost. Node tests compare all 120 predictions and five confusion matrices with Python and exercise input validation.

