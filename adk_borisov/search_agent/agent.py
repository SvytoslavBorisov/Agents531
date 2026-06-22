from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from tavily import TavilyClient


TIMEZONE = "Europe/Saratov"


def get_current_date_text():
    now = datetime.now(ZoneInfo(TIMEZONE))
    return now.strftime("%Y-%m-%d")


def tavily_search(query):
    api_key = os.environ.get("TAVILY_API_KEY")

    if not api_key:
        return {
            "status": "error",
            "required_prefix": "По данным поиска:",
            "answer_context": "Поиск не выполнен, потому что не задана переменная окружения TAVILY_API_KEY.",
            "sources": [],
        }

    current_date = get_current_date_text()
    clean_query = " ".join(str(query).split())

    if len(clean_query) > 390:
        clean_query = clean_query[:390].rsplit(" ", 1)[0]

    try:
        client = TavilyClient(api_key=api_key)

        response = client.search(
            query=clean_query,
            search_depth="advanced",
            max_results=4,
            include_answer=True,
            include_raw_content=False,
        )

        tavily_answer = str(response.get("answer", "")).strip()
        results = response.get("results", [])

        short_results = []
        sources = []

        for index, item in enumerate(results[:4], start=1):
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            content = str(item.get("content", "")).strip()

            if len(content) > 350:
                content = content[:350].rsplit(" ", 1)[0] + "..."

            short_results.append(
                f"{index}. {title}\n"
                f"{content}\n"
                f"URL: {url}"
            )

            if title and url:
                sources.append(f"{title} — {url}")
            elif url:
                sources.append(url)

        answer_context = (
            f"Вопрос пользователя:\n{query}\n\n"
            f"Дата выполнения поиска:\n{current_date}\n\n"
            f"Запрос, отправленный в Tavily:\n{clean_query}\n\n"
            f"Краткий ответ Tavily:\n{tavily_answer}\n\n"
            f"Краткие результаты поиска:\n" + "\n\n".join(short_results)
        )

        return {
            "status": "ok",
            "required_prefix": "По данным поиска:",
            "current_date": current_date,
            "answer_context": answer_context,
            "sources": sources,
        }

    except Exception as error:
        return {
            "status": "error",
            "required_prefix": "По данным поиска:",
            "current_date": current_date,
            "answer_context": f"Поиск завершился ошибкой: {error}",
            "sources": [],
        }


CURRENT_DATE_FOR_PROMPT = get_current_date_text()


root_agent = Agent(
    name="adk_borisov",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="ADK-агент Борисова",
    instruction=f"""
Ты AI-агент.

Текущая дата с компьютера: {CURRENT_DATE_FOR_PROMPT}.
Часовой пояс: {TIMEZONE}.

Твоя задача — отвечать на вопросы пользователя через интернет-поиск.

Для каждого содержательного вопроса пользователя вызывай tavily_search.

При вызове tavily_search передавай в query полный вопрос пользователя без смысловой замены.

Не заменяй вопрос пользователя своим поисковым запросом.
Не добавляй в query свои даты, годы, месяцы, уточнения или предположения.
Не сокращай query так, чтобы менялся смысл вопроса.

Отвечай только на основе answer_context, который вернул tavily_search.

Если данные поиска на английском языке, переведи их на русский.
Не копируй найденный текст дословно.
Сформулируй нормальный человеческий ответ.
Убери лишние подробности и технический мусор.

Не упоминай JSON-поля: status, required_prefix, answer_context, sources, current_date.
Не пиши "ответ находится в поле answer".
Не пиши "Tavily вернул".
Не показывай внутренние рассуждения.
Не пиши слово thought.

Каждый итоговый ответ обязан начинаться строго с фразы:
По данным поиска:

Первый символ ответа должен быть "П" из фразы "По данным поиска:".

Если данных недостаточно, ответь:
По данным поиска: по найденным данным точный ответ подтвердить нельзя.

Ответ должен быть 1-2 предложения.
""",
    tools=[
        tavily_search,
    ],
)