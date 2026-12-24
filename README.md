# SMS Spam Detection

A TF-IDF + Multinomial Naive Bayes classifier that labels a text message as `ham` or `spam`, with a Streamlit demo on top.

[Live demo](https://spam-email-detection--y.streamlit.app/)

## What it does

`service/preprocessing.py` holds one function, `clean()`, which lowercases a message, replaces anything that is not a letter, digit or space, and collapses the whitespace. The notebook and the app both import it, so a message is transformed the same way in training and at prediction time.

`notebook.ipynb` loads the SMS Spam Collection, cleans the text, removes duplicates, splits, trains a scikit-learn pipeline, evaluates it, and exports the fitted pipeline to `weights/spam_classifier.pkl`.

`app.py` loads that file and gives you a small web form: paste a message or pick one of the sample messages, press Predict, and it shows Spam or Not Spam plus the spam confidence. There is an optional checkbox that shows the cleaned text that was actually sent to the model.

The repository is named `spam-email-detection`, but the data is SMS and short text messages. Nothing here has been tested on real email, which brings headers, HTML, quoted threads and much longer bodies that this corpus does not contain.

## Dataset

The UCI SMS Spam Collection, committed at `dataset/spam.csv` and read with `encoding='latin-1'`. The file has five columns; three of them are almost empty and get dropped.

| Step                                  | Messages |
| ------------------------------------- | -------- |
| Raw file                              | 5,572    |
| Exact duplicates in the raw file      | 403      |
| Duplicates after the text was cleaned | 445      |
| Used for training and testing         | 5,127    |

After cleaning and deduplication: 4,498 ham and 629 spam, roughly 88% / 12%.

The order matters. The raw file has 403 exact duplicates; after `clean()` the count rises to 445, because different raw messages collapse to the same cleaned string. Deduplicating after cleaning is what keeps those 42 extra pairs out of the split.

Labels are mapped to `ham = 0`, `spam = 1`. The split is 70/30, stratified, `random_state=42`: 3,588 training messages and 1,539 test messages, 189 of them spam.

Duplicates are removed before the split on purpose. If the same message lands on both sides, the model has already seen the test text and the score is inflated.

## Model

```python
Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', MultinomialNB(class_prior=[0.5, 0.5]))
])
```

TF-IDF turns each message into weighted word counts, down-weighting words that appear in almost every message. Multinomial Naive Bayes then scores the message against the per-class word probabilities and picks the higher one.

`class_prior=[0.5, 0.5]` is the part worth explaining. By default Naive Bayes takes the class frequencies from the training data, so it starts out expecting ham 88% of the time. On this data that prior made the model very reluctant to say spam, and it was the reason the first version missed most of it. Equal priors tell the model to treat the two classes as equally likely and let the words decide.

The fitted pipeline is pickled to `weights/spam_classifier.pkl`, and `app.py` loads that file rather than retraining.

## Results

The report the committed notebook prints, on the 1,539-message test set:

```
              precision    recall  f1-score   support

         ham       0.98      0.99      0.99      1350
        spam       0.95      0.84      0.89       189

    accuracy                           0.97      1539
   macro avg       0.96      0.92      0.94      1539
weighted avg       0.97      0.97      0.97      1539
```

For reference, the earlier version of this notebook, before the text cleaning existed and with default priors, scored accuracy 0.95 with spam precision 1.00, recall 0.58, F1 0.73 on 5,169 uncleaned messages.

| Model                                                           | Accuracy | Spam precision | Spam recall | Spam F1 |
| --------------------------------------------------------------- | -------- | -------------- | ----------- | ------- |
| Earlier version: raw text, default priors, 5,169 messages       | 0.95     | 1.00           | 0.58        | 0.73    |
| Current: cleaned text, `class_prior=[0.5, 0.5]`, 5,127 messages | 0.97     | 0.95           | 0.84        | 0.89    |

The two rows are not a controlled comparison: the dataset changed as well as the model, so the difference cannot be pinned on any one change. The recall gap is the part that matters, and it is large either way.

### Read these numbers with care

The balanced prior was chosen after reading a classification report on this corpus. The report showed that default priors were letting most spam through, and the prior was changed in response. That is a reasonable way to find the problem, but it means the 0.97 accuracy and 0.84 spam recall are not a pristine held-out result: the model was tuned with knowledge of how it scored on a test set from the same corpus.

Confirming the number needs a fresh split or k-fold cross-validation, which is the first item under Next steps.

## Why recall matters more than precision here

With default priors the model had precision 1.00 and recall 0.58: every message it called spam really was spam, but it only caught 58% of them. On the current test set, recall 0.84 still means about 30 of the 189 spam messages go through as normal mail.

The two mistakes are not equally costly. A false negative (spam marked ham) reaches the user. A false positive (ham marked spam) hides a real message, which is annoying and recoverable, since the user can look in the spam folder. Trading precision for recall is the right direction as long as the false positive rate stays tolerable: at 0.95 precision, about one in 20 messages flagged as spam is actually a normal message.

## Project structure

```
spam-email-detection/
├── dataset/
│   └── spam.csv                 # SMS Spam Collection, 5,572 rows
├── service/
│   ├── __init__.py              # makes service a package
│   └── preprocessing.py         # clean(), shared by the notebook and the app
├── weights/
│   └── spam_classifier.pkl      # trained TF-IDF + MultinomialNB pipeline
├── notebook.ipynb               # loading, EDA, cleaning, training, evaluation, export
├── app.py                       # Streamlit demo
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

The Streamlit app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run it from the repository root. `app.py` does `from service.preprocessing import clean`, which resolves because `service/` is a package with an `__init__.py` and the repository root is on the path, and it loads `weights/spam_classifier.pkl` from the working directory.

The notebook runs on the same `requirements.txt`. Open `notebook.ipynb` in Jupyter from the repository root, because it uses the same `from service.preprocessing import clean` and reads `dataset/spam.csv` the same way.

## What I learned

- **Accuracy hid a broken model.** 0.95 accuracy looked fine while the classifier was missing 42% of the spam. On an unbalanced problem the class that matters is the small one, and overall accuracy says almost nothing about it. Precision, recall and F1 for that class are what to look at.
- **Class priors are a modelling choice, not a detail.** One argument moved spam recall from 0.58 to 0.88 in the uncleaned run. The default is not neutral when the data is unbalanced.
- **Preprocessing has to happen in one place.** The first version cleaned the text inside the app but trained on raw messages, so the model was being served input it had never seen. Moving `clean()` into `service/preprocessing.py` and importing it in both places is the fix, and it is a two-line module.
- **Order of cleaning and deduplication matters.** Cleaning raised the duplicate count from 403 to 445. Deduplicating first would have let those 42 pairs through into the split.
- **Stratify the split.** With 12% spam, an unstratified split can leave the test set with a different spam rate than the training set, and the reported numbers drift with it.
- **A model is only useful once it can be called.** Pickling the fitted pipeline and loading it in the app is what turns the notebook into something someone else can try in ten seconds.

## Known limitation

`clean()` keeps only `a-z`, `0-9` and whitespace, so anything outside English is turned into spaces and can end up as an empty string. An Arabic or French message would be classified as ham regardless of its content. The training data is English SMS, so this is consistent, but it is not a multilingual spam filter.

## Next steps

- Write Multinomial Naive Bayes from scratch (tokenize, vocabulary, counts, log probabilities, Laplace smoothing) and compare it with sklearn on identical features.
- Add a `CountVectorizer` row so the comparison separates "my code vs the library" from "raw counts vs TF-IDF".
- Replace the single split with k-fold cross-validation for a result that is not tied to one test set, and choose the prior inside the cross-validation loop.
- Test the app on messages that are not from the corpus, especially short ones, to see how it behaves outside the training distribution.
