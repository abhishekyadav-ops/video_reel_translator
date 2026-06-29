# API configuration and model parameters 
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Single API key shared across all three models
GEMMA_API_KEY = os.getenv("GEMMA_API_KEY")

if not GEMMA_API_KEY:
    raise ValueError("⚠️ CRITICAL: GEMMA_API_KEY is missing or empty in your .env file!")

# Three models in fallback order — Model 1 first, rotate on rate limit
MODEL_1 = "gemma-4-26b-a4b-it"     # Primary    — Gemma 4 Fast MoE
MODEL_2 = "gemma-4-31b-it"          # Fallback   — Gemma 4 Dense
MODEL_3 = "gemini-2.5-flash"        # Last resort — Gemini 2.5 Flash

# Generation config
GENERATION_CONFIG = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "tools": []
}