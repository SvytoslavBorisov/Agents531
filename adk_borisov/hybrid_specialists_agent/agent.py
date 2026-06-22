import os
from datetime import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from tavily import TavilyClient

try:
    from google.adk.tools.agent_tool import AgentTool
except ImportError:
    from google.adk.tools import agent_tool
    AgentTool = agent_tool.AgentTool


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

        parts = []

        if answer:
            parts.append("Краткий ответ поиска:")
            parts.append(answer)

        parts.append("Источники:")

        for item in results[:3]:
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            content = str(item.get("content", "")).strip()

            if len(content) > 300:
                content = content[:300].rsplit(" ", 1)[0] + "..."

            parts.append(f"{title}\n{content}\nURL: {url}")

        return {
            "status": "ok",
            "text": "\n\n".join(parts),
        }

    except Exception as error:
        return {
            "status": "error",
            "text": f"Ошибка поиска: {error}",
        }


def get_calendar_info(query):
    busy_slots = {
        "завтра 10": "Завтра в 10:00 уже есть встреча: созвон по проекту с 10:00 до 10:30.",
        "завтра 12": "Завтра в 12:00 свободно.",
        "завтра 15": "Завтра в 15:00 занято: встреча с командой с 15:00 до 16:00.",
        "сегодня 18": "Сегодня в 18:00 свободно.",
    }

    text = str(query).lower()

    for key, value in busy_slots.items():
        if key in text:
            return value

    return (
        "По тестовому календарю завтра заняты слоты 10:00–10:30 и 15:00–16:00. "
        "Остальное время свободно."
    )


weather_agent = LlmAgent(
    name="WeatherAgent",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Специалист по погоде.",
    instruction="""
Ты WeatherAgent.

Твоя задача — отвечать только на вопросы о погоде.

Если пользователь спрашивает погоду, прогноз, температуру, дождь, снег или ветер, вызови tavily_search.
Передавай в поиск полный вопрос пользователя без выдуманных дат.

После поиска дай короткий ответ на русском языке.
Не отвечай на вопросы о календаре и новостях.
Не используй эмодзи.
""",
    tools=[
        tavily_search,
    ],
)


calendar_agent = LlmAgent(
    name="CalendarAgent",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Специалист по календарю.",
    instruction="""
Ты CalendarAgent.

Твоя задача — имитировать работу с календарём.

Если пользователь спрашивает, есть ли встреча, свободно ли время, занят ли слот или что в календаре, вызови get_calendar_info.

После вызова инструмента дай короткий ответ на русском языке.
Не отвечай на вопросы о погоде и новостях.
Не используй эмодзи.
""",
    tools=[
        get_calendar_info,
    ],
)


news_agent = LlmAgent(
    name="NewsAgent",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Специалист по новостям.",
    instruction="""
Ты NewsAgent.

Твоя задача — отвечать только на вопросы о новостях и актуальных событиях.

Если пользователь спрашивает новости, тренды, последние события или актуальную информацию по теме, вызови tavily_search.
Передавай в поиск полный вопрос пользователя.

После поиска дай краткую сводку на русском языке.
Не отвечай на вопросы о погоде и календаре.
Не используй эмодзи.
""",
    tools=[
        tavily_search,
    ],
)


root_agent = LlmAgent(
    name="CoordinatorAgent",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Координатор, который выбирает нужных специалистов через AgentTool.",
    instruction="""
Ты координатор.

У тебя есть три специалиста:

1. WeatherAgent — отвечает на вопросы о погоде.
2. CalendarAgent — отвечает на вопросы о встречах, календаре и свободном времени.
3. NewsAgent — отвечает на вопросы о новостях и актуальных событиях.

Твоя задача — понять запрос пользователя и вызвать нужных специалистов.

Правила:
1. Если вопрос только про погоду — вызови WeatherAgent.
2. Если вопрос только про календарь — вызови CalendarAgent.
3. Если вопрос только про новости — вызови NewsAgent.
4. Если вопрос содержит несколько частей, вызови нескольких специалистов.
5. Например, если пользователь спрашивает: "Какая погода в Париже и есть ли у меня встреча завтра в 10?", вызови WeatherAgent и CalendarAgent.
6. Если пользователь спрашивает погоду, календарь и новости одновременно, вызови всех трёх специалистов.
7. После вызова специалистов объедини их ответы в один понятный ответ.
8. Не придумывай данные сам.

Формат ответа:

Погода:
<ответ WeatherAgent, если он вызывался>

Календарь:
<ответ CalendarAgent, если он вызывался>

Новости:
<ответ NewsAgent, если он вызывался>

Если какой-то специалист не нужен, не добавляй его раздел.
""",
    tools=[
        AgentTool(agent=weather_agent),
        AgentTool(agent=calendar_agent),
        AgentTool(agent=news_agent),
    ],
)