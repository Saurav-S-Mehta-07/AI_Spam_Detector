# AI Spam Detector 📩

An AI-powered SMS Spam Detection project built using **Python, Natural Language Processing (NLP), and Machine Learning**. It analyses text messages and classifies them as **Spam** or **Genuine**.

The project demonstrates how Machine Learning can help identify suspicious message patterns and raise awareness about SMS-based spam and phishing attempts.

## 🚀 Project Overview

With the increasing number of fraudulent SMS messages, identifying suspicious links and misleading messages has become important.

This project uses Natural Language Processing and Machine Learning techniques to analyse message content and predict whether a given SMS is spam or genuine.

## ✨ Features

- **SMS Classification:** Predicts whether a message is Spam or Genuine.
- **Text Preprocessing:** Processes and prepares text for machine learning.
- **NLP Integration:** Extracts meaningful information from message content.
- **Machine Learning:** Uses a trained classification model to identify message patterns.
- **Interactive Testing:** Allows users to enter messages and view predictions.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Scikit-learn | Machine Learning |
| NLP | Text processing and analysis |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Streamlit | Web interface (if applicable) |

## ⚙️ How It Works

1. **Input:** The user enters an SMS message.
2. **Preprocessing:** The text is cleaned and transformed.
3. **Feature Extraction:** Text is converted into numerical features.
4. **Prediction:** The trained Machine Learning model analyses the features.
5. **Output:** The message is classified as Spam or Genuine.

## 💻 Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the project**

Use the command corresponding to your application entry point:

```bash
streamlit run app.py
```

## 🎯 Example

**Input:**

```text
Congratulations! You have won a cash prize.
Click here to claim your reward.
```

**Expected Output:**

```text
Prediction: SPAM
```

*Predictions depend on the trained model and may not always be accurate.*

## 🌐 Live Demo

Try the deployed application:

**[Add Your Live Project Link Here]**

## 📂 Project Structure

```text
AI-Spam-Detector/
│
├── app.py
├── model/
├── dataset/
├── requirements.txt
├── README.md
└── .gitignore
```

*Adjust the structure above to match the actual repository.*

## ⚠️ Disclaimer

This project is developed for educational and learning purposes. It is a basic SMS spam classification system and is not a guaranteed phishing or banking fraud detection solution. Always verify messages through official bank channels and avoid opening suspicious links.

## 👨‍💻 Author

**Saurav Singh Mehta**

BCA — Artificial Intelligence & Data Science

[GitHub](https://github.com/Saurav-S-Mehta-07)

---

⭐ If you find this project useful, consider giving the repository a star!
