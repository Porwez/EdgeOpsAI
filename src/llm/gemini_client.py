
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Project root: EdgeOpsAI/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load API key from project-root .env
load_dotenv(PROJECT_ROOT / ".env")


def get_gemini_model():
    """Initialize and return the Gemini language model."""

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY not found. Add it to the project-root .env file."
        )

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0.2,
    )
