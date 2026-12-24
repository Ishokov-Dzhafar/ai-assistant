from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_google_genai import ChatGoogleGenerativeAI
from ollama import Client
from sqlalchemy.orm import Session

from app.ai.llm import get_llm, get_local_llm
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.chat import answer, answer_local


router = APIRouter()


@router.post("/ask")
def ask(
    db: Annotated[Session, Depends(get_db)],
    payload: ChatRequest,
    llm: Annotated[ChatGoogleGenerativeAI, Depends(get_llm)]
) -> ChatResponse:
    return ChatResponse(answer=answer(db, payload.question, llm))

@router.post("/ask-local")
def ask_local(
    db: Annotated[Session, Depends(get_db)],
    payload: ChatRequest,
    llm: Annotated[Client, Depends(get_local_llm)]
) -> ChatResponse:
    return ChatResponse(answer=answer_local(db, payload.question, llm))