# AI SPAM DETECTOR

**Think before you click. Check before you trust.**

An intelligent SMS checker powered by Natural Language Processing and Machine Learning.

## Problem statement

SMS phishing and spam messages can imitate banks, delivery companies, prize campaigns and service providers. This project provides an educational, local SMS classification tool that identifies suspicious language patterns without claiming guaranteed fraud detection.

## Features

- Real UCI SMS Spam Collection training
- Consistent NLP preprocessing for training and prediction
- TF-IDF text features
- Multinomial Naive Bayes, Logistic Regression and Linear SVM comparison
- Data-driven model selection with spam recall and false positives considered
- Complete saved sklearn pipeline
- Independent held-out test evaluation
- Premium responsive Streamlit interface
- Light/dark session theme toggle
- Example message population without automatic prediction
- Empty input and missing model error handling
- No paid APIs, external AI services, databases or API keys

## Technology stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- NLTK
- Matplotlib and Seaborn
- Joblib
- Streamlit
- Pytest
- Jupyter and ipykernel

## Dataset source and attribution

The project uses the official [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

The original file is stored unchanged at:

```text
data/raw/SMSSpamCollection
```

The file is tab-separated. Its first field is `ham` or `spam`, and its second field is the SMS message text.

## Dataset setup

Place the official file at:

```text
data/raw/SMSSpamCollection
```

Do not rename it to CSV or modify it.

Actual dataset inspection:

- Physical records: 5,574
- GENUINE/HAM: 4,827
- SPAM: 747
- Missing values: 0
- Duplicate rows/messages: 403
- Conflicting duplicate labels: 0
- Empty messages: 0
- Unique records used for modelling: 5,171

## Project structure

```text
AI_Spam_Detector/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── tests/
│   ├── __init__.py
│   └── test_prediction.py
├── data/
│   ├── raw/
│   │   └── SMSSpamCollection
│   └── processed/
├── models/
│   ├── spam_classifier.joblib
│   └── model_metadata.json
├── reports/
│   ├── model_comparison.csv
│   ├── confusion_matrix.png
│   └── classification_report.txt
└── notebooks/
    └── AI_Spam_Detector_Analysis.ipynb
```

## NLP workflow

1. Normalize Unicode punctuation and whitespace.
2. Lowercase text.
3. Replace URLs with `url_token`.
4. Replace email addresses with `email_token`.
5. Replace phone numbers with `phone_token`.
6. Replace standalone numbers with `number_token`.
7. Remove punctuation while retaining currency symbols.
8. Tokenize with NLTK `wordpunct_tokenize`.
9. Optionally remove stopwords.
10. Join tokens for TF-IDF.

Currency symbols, numbers, URL/email/phone markers, urgency words and promotional words remain available as useful spam signals.

## Machine Learning architecture

Training uses a reproducible 80/20 stratified split with random seed 42. Each candidate uses a sklearn Pipeline containing TF-IDF and a classifier. TF-IDF is fitted only on training data.

Candidate models:

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM

Model selection prioritizes:

1. Spam recall
2. Fewer false positives
3. Spam F1

Accuracy alone is not used for selection.

## Actual model comparison

Backend training results from the current project:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Positives | False Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.979651 | 1.000000 | 0.835938 | 0.910638 | 0 | 21 |
| Logistic Regression | 0.978682 | 0.990741 | 0.835938 | 0.906780 | 1 | 21 |
| Linear SVM | 0.986434 | 0.991379 | 0.898438 | 0.942623 | 1 | 13 |

Selected model: **Linear SVM**.

Reason: it had the highest spam recall, then the fewest false positives, and the highest spam F1 among the candidates.

## Actual evaluation metrics

Independent evaluation of the saved pipeline on the same reproducible held-out split:

- Test records: 1,032
- Accuracy: 0.986434
- Spam precision: 0.991379
- Spam recall: 0.898438
- Spam F1: 0.942623
- Confusion matrix:
  - True genuine: 903
  - False positive: 1
  - False negative: 13
  - True spam: 115

The selected Linear SVM does not expose `predict_proba()`, so the application does not invent a confidence probability.

## Installation

### Standard Python

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### Anaconda setup

Create environment:

```bash
conda create -n spam-detector python=3.11 -y
```

Activate:

```bash
conda activate spam-detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Jupyter kernel:

```bash
python -m ipykernel install --user --name spam-detector --display-name "Python (Spam Detector)"
```

Start Jupyter:

```bash
jupyter notebook
```

Open:

```text
notebooks/AI_Spam_Detector_Analysis.ipynb
```

## Model training

```bash
python -c "from src.train import train_and_save; train_and_save()"
```

This trains all three models, writes reports, selects the best model, saves the complete pipeline and writes metadata.

## Application execution

From the project root:

```bash
streamlit run app.py
```

The application loads `models/spam_classifier.joblib`. If the model is missing and the official dataset exists, the backend trains it once and saves it. If both are missing, it raises an actionable error.

## Tests

```bash
pytest -q
```

Current test result: 14 tests passed.

## Deployment instructions

For Streamlit Community Cloud:

1. Push the project to GitHub.
2. Create a Streamlit Community Cloud app.
3. Select the repository and branch.
4. Set the main file to `app.py`.
5. Set Python to 3.11 where the platform provides that option.
6. Confirm `requirements.txt` is detected.
7. Confirm `models/spam_classifier.joblib` is committed and available.
8. Deploy.

The model is approximately 227 KB and is safe to commit. The app should load it without training. The dataset is approximately 478 KB and can also remain in the repository.

No deployment link is claimed here because the application has not been published through this session.

## Screenshots

Screenshots are intentionally not included because no published application or browser capture was performed in this session.

## Limitations

- This is a text classifier, not a guaranteed phishing or banking-fraud detector.
- The model may miss novel attacks and adversarial wording.
- Linear SVC does not provide probability estimates.
- A normal-looking message can still be malicious.
- The application does not inspect URLs or external websites.
- Mobile browser testing was not performed in this environment.
- Theme switching was implemented through Streamlit session state; browser-level visual testing was not performed.

## Security disclaimer

AI predictions are not a guarantee of safety. Never share OTPs, passwords or banking credentials through suspicious links. Verify banking or account requests through official applications or phone numbers.

## Future improvements

- Calibrated probability estimates
- URL/domain reputation checks
- Better handling of multilingual SMS
- Adversarial/robustness testing
- User feedback and monitoring
- Threshold tuning for spam recall versus false positives
- Additional explainability
- Production logging and privacy controls

## Author

Saurav Singh Mehta  
BCA — Artificial Intelligence & Data Science

GitHub: https://github.com/Saurav-S-Mehta-07
