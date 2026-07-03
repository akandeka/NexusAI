import os
import sys
import joblib
import json
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class FakeNewsAgent:
    def __init__(self, model_path="fake_news_model.pkl", vectorizer_path="tfidf_vectorizer.pkl"):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant", # Using standard groq model
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )
        self._load_model()
        
    def _load_model(self):
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            print("Successfully loaded ML model and vectorizer.")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Make sure to run train_fake_news_model.py first.")

    def analyze_news(self, article_text: str) -> dict:
        if not self.model or not self.vectorizer:
            return {"error": "Model not loaded. Please train the model first."}
            
        # 1. Prepare and Predict
        # TF-IDF transformation expects an iterable of strings
        X_tfidf = self.vectorizer.transform([article_text])
        
        prediction_idx = self.model.predict(X_tfidf)[0]
        prediction_probs = self.model.predict_proba(X_tfidf)[0]
        
        # 1 is True, 0 is Fake
        is_true = prediction_idx == 1
        prediction_label = "True News" if is_true else "Fake News"
        confidence_score = float(prediction_probs[prediction_idx])
        
        # 2. Generate Explanation using LLM
        prompt = f"""
You are an expert fact-checker and AI assistant analyzing news articles.
An machine learning model has analyzed the following news article and predicted it to be: {prediction_label}.
The model's confidence score for this prediction is: {confidence_score * 100:.1f}%.

News Article:
\"\"\"
{article_text}
\"\"\"

Based on the article's text style, structure, the claims made, and the model's prediction, provide a SHORT, CONCISE explanation (max 3 sentences) of why this article is likely {prediction_label.lower()}. 
If the prediction is Fake News, clearly state that the news is likely fake and briefly explain why (e.g., sensationalist language, lack of credible sources, unbelievable claims).
If the prediction is True News, state that the news is likely true and briefly explain why (e.g., objective tone, reporting of verifiable events).

Explanation:
"""
        try:
            response = self.llm.invoke(prompt)
            explanation = response.content.strip()
        except Exception as e:
            explanation = f"Could not generate explanation due to LLM error: {e}"

        result = {
            "prediction": prediction_label,
            "confidence_score": round(confidence_score * 100, 2),
            "explanation": explanation
        }
        
        return result

# Initialize agent globally for the AgentCore runtime
agent = FakeNewsAgent()

def agent_invocation(payload, context=None):
    """Handler for agent invocation in AgentCore runtime"""
    print("Received payload:", payload)
    
    # Extract article text from payload
    article_text = payload.get("prompt", "")
    if not article_text:
        return {"error": "No article text provided in 'prompt' field."}
        
    result = agent.analyze_news(article_text)
    return {"result": result}

if __name__ == "__main__":
    # For local testing if run directly
    if len(sys.argv) > 1:
        test_article = " ".join(sys.argv[1:])
    else:
        test_article = "The economy is growing at a steady pace according to the latest reports."
    print("Testing locally...")
    res = agent.analyze_news(test_article)
    print(json.dumps(res, indent=2))
