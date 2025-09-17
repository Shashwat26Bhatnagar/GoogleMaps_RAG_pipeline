# narrating_agent/gemini_client.py

from openai import OpenAI
from .config import OPENROUTER_API_KEY,GEMINI_API_URL

client = OpenAI(
    base_url=GEMINI_API_URL,
    api_key=OPENROUTER_API_KEY,
)
