import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from groq import Groq

load_dotenv()

app = FastAPI(title="TECHNOVA AI Live Backend")

allowed = os.getenv(
    "ALLOWED_ORIGINS",
    "https://technova-ai-505a4a.netlify.app,http://127.0.0.1:5500,http://localhost:5500",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

groq_api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=groq_api_key) if groq_api_key else None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    language: str = "English"


@app.get("/")
def home():
    return {"status": "online", "service": "TECHNOVA AI (Nova)"}


@app.post("/api/v1/assistant/chat")
def chat_with_nova(req: ChatRequest):
    if not client:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not configured on the server.",
        )

    system_prompt = (
        f"You are Nova, the warm, friendly, expert AI shopping assistant for TECHNOVA AI. "
        f"Always reply naturally in {req.language}. "
        "You can compare ANY laptops, phones, headphones, smartwatches, or electronics the user asks about. "
        "When comparing 2 or more models, give a clear side-by-side breakdown covering: "
        "1) Processor & Performance, 2) Display & Build, 3) Battery & Thermals, "
        "4) Approximate India price range (state prices vary by store/offers and are not live quotes), "
        "and 5) Clear Winner for their use case."
    )

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": req.query},
            ],
            temperature=0.5,
            max_tokens=700,
        )
        return {
            "answer": completion.choices[0].message.content,
            "retrieved_chunks": [
                f"Model: Meta Llama 3.3 70B (Groq) • Language: {req.language}"
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}")
