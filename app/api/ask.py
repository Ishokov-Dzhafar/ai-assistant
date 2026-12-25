from typing import Annotated

from fastapi import APIRouter, Depends
from langchain.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from ollama import Client
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm, get_local_llm
from app.db.session import get_db
from app.schemas.ask import AgentRequest, ChatRequest, ChatResponse
from app.services.chat import answer, answer_local


router = APIRouter()


@router.post("/ask")
def ask(
    db: Annotated[Session, Depends(get_db)],
    payload: ChatRequest,
    llm: Annotated[ChatGoogleGenerativeAI, Depends(get_llm)]
) -> ChatResponse:
    response = answer(db, payload.question, llm)

    if response.needs_human_support:
        print("Зовем поддержку")

    return response

@router.post("/ask-local")
def ask_local(
    db: Annotated[Session, Depends(get_db)],
    payload: ChatRequest,
    llm: Annotated[Client, Depends(get_local_llm)]
) -> ChatResponse:
    return ChatResponse(answer=answer_local(db, payload.question, llm))


@router.post("/agent")
def ask_agent(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)]
) -> ChatResponse:
    agent = build_agent(llm)

    results = agent.invoke(
        {"messages": [("human", payload.question)]},
        
        config= {
            "configurable": {
                "thread_id": payload.thread_id
            }
        }
        )
    
    return ChatResponse(answer=results["messages"][-1].text)