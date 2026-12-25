


from langchain_google_genai import ChatGoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.repositories.chunks import search_chunks

from langchain_core.prompts import ChatPromptTemplate

from ollama import Client
from app.config import settings
from app.schemas.ask import ChatResponse
from app.services.knowladge import get_context


def answer(db: Session, question: str, llm: ChatGoogleGenerativeAI) -> ChatResponse:
    context = get_context(db, question)

    if not context:
        return ChatResponse(
             answer="В базе нет подходящих данных.",
             source_ids=[],
             needs_human_support=True
            )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст: {context}. Вопрос: {question}")
    ])

    llm = llm.with_structured_output(schema=ChatResponse)

    chain = prompt | llm
    return chain.invoke({"context": context, "question": question})

def answer_local(db: Session, question: str, llm: Client):
    context = get_context(db, question)

    if not context:
            return "В базе нет подходящих данных."

    response = llm.generate(
        system=SYSTEM_PROMPT, 
        prompt=f"Контекст: {context}. Вопрос: {question}", 
        model=settings.ollama_model,
        think=False
        )

    return response.response
