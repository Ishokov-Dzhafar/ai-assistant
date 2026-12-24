import os
from enum import StrEnum
from pathlib import Path
import sys

from google import genai
from google.genai import types

from langchain.agents import create_agent
from langchain.tools import tool
from pgvector import Vector
import psycopg
from pgvector.psycopg import register_vector
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from ollama import Client
from app.ai.embedding import EmbeddingTaskType, embed
from app.ai.prompts import SYSTEM_PROMPT
from app.config import settings

from dotenv import load_dotenv

from app.db.session import get_db
from app.services.chat import answer
from app.services.knowladge import search

load_dotenv()


@tool
def search_base(question: str):
    """Ищет допольнительный контекст о проекте изходаа из вопроса."""
    return get_context(question)


def main():
    # if "index" in sys.argv:
    #     index_documents()
    #     print("Documents indexed successfully.")
    #     return

    llm = ChatGoogleGenerativeAI(model=settings.chat_model, temperature=0.2, api_key=settings.chat_model_api_key)

    if "agent" in sys.argv:
        agent = create_agent(
            llm,
            tools=[search_base],
            system_prompt=SYSTEM_PROMPT
            + "Перед ответом пользователю, найди дополнительную информацию через search_base",
        )


    while True:
        question = input("Введите вопрос:  ")

        if "search" in sys.argv:
            for id, content, distance in search(question):
                print(f"ID: {id}, Distance: {distance:.4f}\nContent: {content}\n")
                print("-" * 80)
        if "agent" in sys.argv:
            response = agent.invoke({
                "messages": [
                    {"role": "user", "content": question}
                ]
            })
            print("Ответ: ", response["messages"][-1])
        else:
            resonse = answer(get_db, question, llm)
            print("Ответ: ", resonse)


if __name__ == "__main__":
    main()