# Spam Email Detection

Classify emails as **spam** or **ham** from the message text.

- **Difficulty:** Easy
- **Team size:** 1-2

## Dataset

Pick one:

- Enron Spam
- SpamAssassin Public Corpus
- UCI SMS Spam Collection

## Approach

Classic NLP: clean the text, vectorise with TF-IDF, train a Multinomial Naive Bayes baseline, then compare against a linear model. Watch for overfitting on specific keywords.

## Deliverables

- `notebook.ipynb` — data loading, EDA, preprocessing, model building, evaluation, model export
- Streamlit app (`app.py` + `model/predict.py`) that takes pasted text and shows the prediction with confidence
- `requirements.txt`, `README.md`

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Metrics

Accuracy is misleading on imbalanced data. Report precision, recall and F1 for the spam class.
