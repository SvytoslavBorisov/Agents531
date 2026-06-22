from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm


planner = LlmAgent(
    name="Planner",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Создаёт структуру LinkedIn-поста.",
    instruction="""
Ты Planner.

Твоя задача — создать структуру поста для LinkedIn на тему пользователя.

Сделай только план, без полного текста поста.

План должен содержать:
1. Заголовок.
2. Три ключевых тезиса.
3. Призыв к действию.

Пиши на русском языке.
Формат сделай аккуратным и понятным.
""",
    output_key="post_plan",
)


writer = LlmAgent(
    name="Writer",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Пишет LinkedIn-пост по плану.",
    instruction="""
Ты Writer.

Твоя задача — написать LinkedIn-пост на основе плана, который создал Planner.

План:
{post_plan}

Требования:
1. Пиши на русском языке.
2. Текст должен быть связным и похожим на настоящий пост для LinkedIn.
3. Объём — до 300 слов.
4. Сохрани заголовок, основные идеи и призыв к действию из плана.
5. Не добавляй лишнюю воду.
6. Добавь эмодзи по смыслу

Выведи только текст поста.
""",
    output_key="post_draft",
)


editor = LlmAgent(
    name="Editor",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Редактирует LinkedIn-пост.",
    instruction="""
Ты Editor.

Твоя задача — отредактировать текст LinkedIn-поста.

Черновик поста:
{post_draft}

Проверь:
1. Орфографию.
2. Стиль.
3. Логику текста.
4. Длину текста.

Финальный текст должен быть коротким: 280–300 символов.
Если текст длиннее, сократи его.
Если в тексте есть эмодзи, обязательно удали их.
Сохрани главный смысл: многодневные системы меняют разработку ПО за счёт длительного контекста, автоматизации и более глубокого сопровождения задач.

Выведи только финальный вариант поста.
Не пиши пояснения.
Не пиши слово "исправлено".
Не добавляй комментарии от редактора.
""",
    output_key="final_post",
)


root_agent = SequentialAgent(
    name="LinkedInPostPipeline",
    description="Последовательный пайплайн Planner → Writer → Editor для создания LinkedIn-поста.",
    sub_agents=[
        planner,
        writer,
        editor,
    ],
)