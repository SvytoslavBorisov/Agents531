from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.genai import types


READY_PHRASE = "Описание продукта готово к публикации"


def start_state(callback_context):
    callback_context.state["iteration_count"] = 0
    callback_context.state["current_description"] = ""
    callback_context.state["critic_result"] = ""


def count_iteration(callback_context):
    callback_context.state["iteration_count"] = callback_context.state.get("iteration_count", 0) + 1


def clean(text):
    text = str(text).lower().strip()

    for symbol in [".", "!", "?", '"', "'", "«", "»", ":", "-", "—"]:
        text = text.replace(symbol, "")

    return " ".join(text.split())


def first_non_empty_line(text):
    for line in str(text).splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def critic_says_ready(critic_text):
    first_line = first_non_empty_line(critic_text)
    return clean(first_line).startswith(clean(READY_PHRASE))


def exit_loop(callback_context):
    critic_text = callback_context.state.get("critic_result", "")

    if critic_says_ready(critic_text):
        callback_context.actions.escalate = True

        return types.Content(
            role="model",
            parts=[
                types.Part(
                    text=callback_context.state.get("current_description", "").strip()
                )
            ],
        )

    return None


def final_output(callback_context):
    final_description = callback_context.state.get("current_description", "").strip()
    iteration_count = callback_context.state.get("iteration_count", 0)

    return types.Content(
        role="model",
        parts=[
            types.Part(
                text=(
                    "Финальная версия:\n"
                    f"{final_description}\n\n"
                    "Количество итераций:\n"
                    f"{iteration_count}"
                )
            )
        ],
    )


generator = LlmAgent(
    name="Generator",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Создаёт краткое техническое описание продукта.",
    include_contents="none",
    instruction="""
Ты Generator.

Пользователь задаёт тему продукта.

Напиши техническое описание продукта примерно на 100 слов.

Обязательно укажи:
1. что это за продукт;
2. для чего он нужен;
3. основные функции;
4. пользу для пользователя;
5. отличие от похожих устройств.

Пиши одним цельным абзацем.
Не используй список, заголовки, кавычки, эмодзи и комментарии.
Выведи только описание продукта.
""",
    output_key="current_description",
)


critic = LlmAgent(
    name="Critic",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Оценивает описание по трём критериям.",
    include_contents="none",
    instruction="""
Ты Critic.
Лояльно оцени описание продукта:

{current_description}

Проверь только три критерия:
1. ясность;
2. выгода для пользователя;
3. уникальность.

Если все три критерия выполнены, ответь строго одной строкой:
Описание продукта готово к публикации!

После этой строки ничего не пиши.

Если есть хотя бы одна проблема, не пиши фразу "Описание продукта готово к публикации".
Вместо этого выведи только 2-3 конкретных замечания в виде маркированного списка.

Не переписывай описание сам.
Не используй эмодзи.
Не добавляй общий анализ.
""",
    before_agent_callback=count_iteration,
    output_key="critic_result",
)


refiner = LlmAgent(
    name="Refiner",
    model=LiteLlm(model="ollama_chat/llama3.1:8b"),
    description="Улучшает описание по замечаниям Critic.",
    include_contents="none",
    instruction="""
Ты Refiner.

Описание:
{current_description}

Замечания Critic:
{critic_result}

Номер итерации:
{iteration_count}

Перепиши описание так, чтобы исправить замечания Critic.

Требования:
1. примерно 100 слов;
2. один цельный технический абзац;
3. понятна польза для пользователя;
4. есть отличие от похожих устройств;
5. без эмодзи;
6. без заголовков;
7. без комментариев;
8. без маркированных списков;
9. не пиши слова "Финальная версия";
10. не пиши количество итераций.

Выведи только улучшенное описание продукта.
""",
    before_agent_callback=exit_loop,
    output_key="current_description",
)


loop_agent = LoopAgent(
    name="ImprovementLoop",
    description="Цикл Critic → Refiner.",
    sub_agents=[
        critic,
        refiner,
    ],
    max_iterations=3,
    after_agent_callback=final_output,
)


root_agent = SequentialAgent(
    name="ProductDescriptionLoopAgent",
    description="Generator → LoopAgent(Critic → Refiner).",
    sub_agents=[
        generator,
        loop_agent,
    ],
    before_agent_callback=start_state,
)