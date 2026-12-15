from functools import cache
import os

from langchain_google_genai import ChatGoogleGenerativeAI

from ollama import Client

from app.config import settings, OLLAMA_HOST

@cache
def get_llm():
    return ChatGoogleGenerativeAI(
        model=settings.chat_model, 
        temperature=0.2,
        effort=0.5,
        api_key=settings.gemini_api_key,
        max_retries=0,
        timeout=120
    )

@cache
def get_local_llm():
    return Client(
        host=OLLAMA_HOST, 
        #model=settings.ollama_model, 
        timeout=120, 
        #temperature=0.2, 
        #max_retries=0, 
        #effort=0.5
    )