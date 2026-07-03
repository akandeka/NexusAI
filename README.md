# 🕵️‍♂️ Fake News Detection Agent

This repository contains a full-stack AI application designed to analyze news articles and determine their authenticity. It combines a traditional Machine Learning model (Logistic Regression) for classification with a Large Language Model (Groq / Llama 3) to provide human-readable explanations of the results.

## 🌟 Features

- **Machine Learning Classification**: Uses a Logistic Regression model trained on `True.csv` and `Fake.csv` datasets with TF-IDF vectorization.
- **AI-Powered Explanations**: Uses LangChain and Groq's `llama-3.1-8b-instant` LLM to provide concise reasoning for why an article is predicted to be true or fake.
- **FastAPI Web UI**: Provides a clean web interface (`web_app.py`) to easily submit articles for analysis and view the results.

## 🛠️ Set-up & Pre-requisites

### System Requirements

- **Python**: 3.10 or newer
- **uv**: Fast Python package installer (recommended) or `pip`

### API Keys

- **GROQ API Key**: Required for the LangChain agent to generate explanations.
  - Sign up at [console.groq.com](https://console.groq.com)
  - Create an API key in your account settings

## 📦 Installation

### Step 1: Install Dependencies

```bash
# If using uv (recommended)
uv sync

# Or using standard pip
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Create a `.env` file in the project root directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## 🚀 Usage

### 1. Training the Model (Optional)

The pre-trained model (`fake_news_model.pkl`) and vectorizer (`tfidf_vectorizer.pkl`) are included. If you need to re-train the model, ensure `True.csv` and `Fake.csv` are in the project root and run:

```bash
python train_fake_news_model.py
```
This will train the model, evaluate it, and generate the `.pkl` files.

### 2. Testing the Agent Locally

You can test the agent directly from the command line:

```bash
python 03_fake_news_agent.py "Insert your news article text here..."
```

### 3. Running the Web Application

To launch the FastAPI web UI:

```bash
uvicorn web_app:app --host 0.0.0.0 --port 8000 --reload
```
or run the script directly:
```bash
python web_app.py
```

Once running, open your browser and navigate to `http://localhost:8000` to access the Fake News Analyzer UI.

## 📂 Project Structure

- `03_fake_news_agent.py`: The core LangChain agent logic bridging the ML model and the Groq LLM.
- `train_fake_news_model.py`: Script to train the Logistic Regression model using TF-IDF.
- `web_app.py`: FastAPI backend that serves the REST API and static UI.
- `static/`: Contains the frontend web interface (`index.html`).
- `Fake.csv` / `True.csv`: Datasets for training the Fake News model.
- `fake_news_model.pkl` / `tfidf_vectorizer.pkl`: Saved models used by the agent.
