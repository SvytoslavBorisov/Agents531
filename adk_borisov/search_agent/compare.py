import asyncio
import uuid
import warnings
from litellm import completion
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import agent


warnings.filterwarnings("ignore")

def ask_llm(question):
    answer = completion(
        model="ollama_chat/llama3.1:8b",
        messages=[
            {
                "role": "system",
                "content": "Ты обычная языковая модель без доступа к интернету. Отвечай кратко на русском.",
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    return answer.choices[0].message.content


async def ask_agent(question):
    sessions = InMemorySessionService()
    session_id = str(uuid.uuid4())

    await sessions.create_session(
        app_name="app",
        user_id="user",
        session_id=session_id,
    )

    runner = Runner(
        agent=agent.root_agent,
        app_name="app",
        session_service=sessions,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=question)],
    )

    result = ""

    async for event in runner.run_async(
        user_id="user",
        session_id=session_id,
        new_message=message,
    ):
        if event.is_final_response():
            for part in event.content.parts:
                if part.text:
                    result += part.text

    return result


async def main():
    question = input("Введите вопрос: ").strip()

    if question == "":
        question = "Какой курс доллара на сегодня?"

    print("\nВОПРОС:")
    print(question)

    print("\n1. Ответ обычной модели без интернета:")
    print(ask_llm(question))

    print("\n2. Ответ агента с интернетом:")
    print(await ask_agent(question))

    input("\nНажмите Enter, чтобы закрыть окно...")


asyncio.run(main())