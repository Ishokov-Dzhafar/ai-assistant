from functools import cache
import os

from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI

from ollama import Client

from app.config import settings, OLLAMA_HOST

@cache
def get_llm():
    return init_chat_model(
        model=settings.chat_model, 
        model_provider=settings.chat_model_provider,
        temperature=0.2,
        effort=0.5,
        api_key=settings.chat_model_api_key,
        max_retries=0,
        timeout=120
    )

@cache
def get_local_llm():
    return Client(
        host=OLLAMA_HOST, 
        timeout=120, 
    )