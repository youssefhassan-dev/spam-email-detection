# 📩 SMS Spam Detection
 
A machine learning app that classifies a text message as **spam** or **ham** (not spam), using TF-IDF and Multinomial Naive Bayes.
 
**[▶ Live demo](https://spam-email-detection--y.streamlit.app/)**
 
> Despite the repository name, the model is trained on **SMS messages**, not emails.
 
## Features
 
- Type a message or pick a sample
- Get a prediction with the spam probability
- View the cleaned text that the model received
- The same cleaning function is used for training and prediction
 
## Results
 
Test set of 1,539 messages (189 spam):
 
| Class | Precision | Recall | F1-score |
| ----- | --------: | -----: | -------: |
| Ham   |      0.98 |   0.99 |     0.99 |
| Spam  |      0.95 |   0.84 |     0.89 |
 
**Accuracy: 97%**
 
| Confusion matrix | Predicted ham | Predicted spam |
| ---------------- | ------------: | -------------: |
| **Actual ham**   |         1,341 |              9 |
| **Actual spam**  |            30 |            159 |
 
**5-fold cross-validation** (mean ± standard deviation):
 
| Accuracy    | Spam precision | Spam recall | Spam F1     |
| ----------- | -------------- | ----------- | ----------- |
| 0.975 ± 0.004 | 0.940 ± 0.014 | 0.854 ± 0.025 | 0.895 ± 0.019 |
 
> The class prior was chosen after looking at results on this dataset, so these scores may be slightly optimistic.
 
## How It Works
 
1. **Clean:** lowercase the text, replace punctuation and symbols with spaces, and collapse extra spaces
2. **Deduplicate:** remove repeated messages *after* cleaning, so copies cannot appear in both train and test
3. **Split:** 70% train, 30% test, stratified (`random_state=42`)
4. **Vectorize:** convert text to TF-IDF features
5. **Classify:** `MultinomialNB(class_prior=[0.5, 0.5])`
 
**Why equal priors?** The data is imbalanced (88% ham, 12% spam). With the default priors, the model missed much more spam. Equal priors improve spam recall.
 
## Dataset
 
[SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), included as `dataset/spam.csv`.
 
| Raw messages | After cleaning and deduplication | Ham   | Spam |
| -----------: | -------------------------------: | ----: | ---: |
|        5,572 |                            5,127 | 4,498 |  629 |
 
## Getting Started
 
```bash
git clone https://github.com/youssefhassan-dev/spam-email-detection.git
cd spam-email-detection
 
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
pip install -r requirements.txt
streamlit run app.py
```
 
To retrain the model:
 
```bash
pip install jupyter
jupyter notebook notebook.ipynb
```
 
## Project Structure
 
```
spam-email-detection/
├── app.py                    # Streamlit app
├── notebook.ipynb            # Exploration, training and evaluation
├── requirements.txt
├── dataset/
│   └── spam.csv
├── service/
│   ├── __init__.py
│   └── preprocessing.py      # Shared text cleaning
└── weights/
    └── spam_classifier.pkl   # Trained pipeline
```
 
## Limitations
 
- English only: the cleaning step removes non-Latin text such as Arabic
- Not tested on real emails
- About 16% of spam in the test set was missed

## Author
 
**Youssef Hassan** · [GitHub](https://github.com/youssefhassan-dev)
 
