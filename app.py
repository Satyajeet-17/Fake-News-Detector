from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import re
from news_verifier import verify_news

app = FastAPI(title="Fake News Detection API (XGBoost + 20k TF-IDF + Tavily/Gemini Verifier)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("models/final_xgb_model.pkl")
tfidf = joblib.load("models/final_tfidf.pkl")


class ArticleRequest(BaseModel):
    title: str = ""
    text: str = ""
    strip_reuters: bool = False


class VerifyRequest(BaseModel):
    title: str = ""
    text: str = ""


@app.get("/")
def health_check():
    return {"status": "online", "pipeline": "XGBoost + 20k TF-IDF + Tavily/Gemini"}


@app.post("/predict")
def predict_news(req: ArticleRequest):
    content = f"{req.title} {req.text}".strip()

    if req.strip_reuters:
        content = re.sub(r"reuters", "", content, flags=re.IGNORECASE)

    X_vec = tfidf.transform([content])

    pred_num = int(model.predict(X_vec)[0])
    probabilities = model.predict_proba(X_vec)[0]

    label = "REAL" if pred_num == 1 else "FAKE"
    confidence = float(max(probabilities) * 100)

    return {
        "prediction": label,
        "class_id": pred_num,
        "confidence": round(confidence, 2),
        "prob_fake": round(float(probabilities[0]) * 100, 2),
        "prob_real": round(float(probabilities[1]) * 100, 2)
    }


@app.post("/verify-live")
def verify_live_news(req: VerifyRequest):
    try:
        result = verify_news(req.title, req.text)
        # Handle both Pydantic NewsVerification object and fallback dict (when no results found)
        if hasattr(result, "model_dump"):
            return result.model_dump()
        if hasattr(result, "dict"):
            return result.dict()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
