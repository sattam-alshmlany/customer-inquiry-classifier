# Customer Inquiry Classifier (Arabic)

A small web app that reads an Arabic customer inquiry, predicts its type and suggests a reply for an employee to review.

**Try it:** https://sattam-inquiry-classifier.streamlit.app

**Types:** login, contracts, salaries, complaints, general questions.

## Why

Support teams read every message just to decide where it goes. This app does that first step, and sends the message to a person when it is not sure.

## How it works

1. **Clean** the text, so different spellings of the same Arabic word match.
2. **Classify** it with a model trained on short pieces of words (TF-IDF and logistic regression, scikit-learn).
3. **Check the confidence.** Below 45%, the app asks for a person instead of guessing.
4. **Suggest** a reply for the predicted type.

## Results

Each sentence was tested by a model that had not seen it (5-fold cross-validation).

| Method | Accuracy |
|---|---|
| Keyword rules | 63% |
| Trained model | 83% (average of 10 runs) |

With only 100 examples, the model scored about the same as the keywords. It pulled ahead after the data grew to 200.

## Limits

- The 200 sentences are made up, not real customer messages, and some are similar to each other. Accuracy on real messages may be lower.
- Each message gets one type, even if it covers two topics.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Measure the accuracy with `python evaluate.py`. To run the tests, install `pytest` and run `python -m pytest`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web page |
| `classifier.py` | Keyword rules and the trained model |
| `evaluate.py` | Compares both methods |
| `data.csv` | Example sentences and their types |
| `replies.py` | Suggested replies |

Built with the help of AI.
