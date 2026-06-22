import os
from datetime import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from tavily import TavilyClient


TIMEZONE = "Europe/Saratov"
MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")


def get_current_date():
    return datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d")


def tavily_search(query):
    api_key = os.environ.get("TAVILY_API_KEY")

    if not api_key:
        return {
            "status": "error",
            "text": "Поиск не выполнен, потому что не задан TAVILY_API_KEY.",
        }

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

        answer = str(response.get("answer", "")).strip()
        results = response.get("results", [])

        text_parts = []

        if answer:
            text_parts.append("Краткий ответ поиска:")
            text_parts.append(answer)

        text_parts.append("\nНайденные источники:")

        for index, item in enumerate(results[:4], start=1):
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            content = str(item.get("content", "")).strip()

            if len(content) > 350:
                content = content[:350].rsplit(" ", 1)[0] + "..."

            text_parts.append(
                f"{index}. {title}\n"
                f"{content}\n"
                f"URL: {url}"
            )

        return {
            "status": "ok",
            "date": get_current_date(),
            "query": clean_query,
            "text": "\n\n".join(text_parts),
        }

    except Exception as error:
        return {
            "status": "error",
            "text": f"Поиск завершился ошибкой: {error}",
        }


education_researcher = LlmAgent(
    name="EducationResearcherSeq",
    model=MODEL,
    description="Последовательный исследователь новостей по ИИ в образовании.",
    instruction="""
Ты исследователь по теме ИИ в образовании.

Найди через tavily_search новости и тренды по использованию ИИ в образовании.
После поиска кратко выдели 3-4 главные идеи.

Пиши на русском языке.
Не добавляй факты без данных поиска.
Ответ должен быть кратким.
""",
    tools=[tavily_search],
    output_key="education_result",
)


medicine_researcher = LlmAgent(
    name="MedicineResearcherSeq",
    model=MODEL,
    description="Последовательный исследователь новостей по ИИ в медицине.",
    instruction="""
Ты исследователь по теме ИИ в медицине.

Найди через tavily_search новости и тренды по использованию ИИ в медицине.
После поиска кратко выдели 3-4 главные идеи.

Пиши на русском языке.
Не добавляй факты без данных поиска.
Ответ должен быть кратким.
""",
    tools=[tavily_search],
    output_key="medicine_result",
)


finance_researcher = LlmAgent(
    name="FinanceResearcherSeq",
    model=MODEL,
    description="Последовательный исследователь новостей по ИИ в финансах.",
    instruction="""
Ты исследователь по теме ИИ в финансах.

Найди через tavily_search новости и тренды по использованию ИИ в финансах.
После поиска кратко выдели 3-4 главные идеи.

Пиши на русском языке.
Не добавляй факты без данных поиска.
Ответ должен быть кратким.
""",
    tools=[tavily_search],
    output_key="finance_result",
)


aggregator = LlmAgent(
    name="AggregatorSeq",
    model=MODEL,
    description="Собирает общий дайджест после последовательного исследования.",
    instruction="""
Ты агрегатор результатов исследования.

Тебе переданы результаты трёх исследователей.

ИИ в образовании:
{education_result}

ИИ в медицине:
{medicine_result}

ИИ в финансах:
{finance_result}

Сформируй единый дайджест на русском языке объёмом 200–250 слов.

В дайджесте:
1. Кратко опиши общий тренд.
2. Отдельно упомяни образование, медицину и финансы.
3. Покажи, чем отличаются применения ИИ в этих отраслях.
4. В конце сделай общий вывод.

Не используй эмодзи.
Не пиши технические JSON-поля.
Не упоминай, что текст был получен от агентов.
""",
    output_key="final_digest",
)


root_agent = SequentialAgent(
    name="SequentialAIDigestAgent",
    description="Последовательная версия: образование → медицина → финансы → агрегатор.",
    sub_agents=[
        education_researcher,
        medicine_researcher,
        finance_researcher,
        aggregator,
    ],
)