from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_google_genai import ChatGoogleGenerativeAI
from ollama import Client

from app.ai.llm import get_llm, get_local_llm
from app.schemas.ask import ChatRequest, ChatResponse
from main import answer, answer_local



router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[ChatGoogleGenerativeAI, Depends(get_llm)]
) -> ChatResponse:
    return ChatResponse(answer=answer(payload.question, llm))

@router.post("/ask-local")
def ask_local(
    payload: ChatRequest,
    llm: Annotated[Client, Depends(get_local_llm)]
) -> ChatResponse:
    return ChatResponse(answer=answer_local(payload.question, llm))