import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

import importlib

# Load the Fake News ML Agent
fake_news_module = importlib.import_module("03_fake_news_agent")
agent = fake_news_module.agent

load_dotenv()

app = FastAPI(title="Fake News Analyzer UI")

# Ensure static directory exists
os.makedirs("static", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

class AnalyzeRequest(BaseModel):
    article: str

class AnalyzeResponse(BaseModel):
    prediction: str
    confidence_score: float
    explanation: str

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r") as f:
        return f.read()

@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    try:
        # Invoke the Fake News agent
        result = agent.analyze_news(request.article)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
            
        return AnalyzeResponse(
            prediction=result["prediction"],
            confidence_score=result["confidence_score"],
            explanation=result["explanation"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=True)
