# GigaChat Provider для LiteLLM

Кастомный провайдер GigaChat для LiteLLM Proxy. Позволяет использовать модели GigaChat через единый OpenAI-совместимый API с управлением ключами, биллингом и rate limits.

[English version](README.md)

## Возможности

- **Полная трансформация форматов**: OpenAI ↔ GigaChat
- **Function Calling / Tools**: `tools` → `functions` и обратно
- **Structured Output**: поддержка `response_format` с JSON Schema
- **Streaming**: синхронный и асинхронный
- **Изображения**: base64 и URL, автозагрузка в GigaChat
- **OAuth**: автоматическое управление токенами
- **Docker**: готовый к production деплой

## Быстрый старт (Docker)

```bash
# 1. Скопировать .env
cp .env.example .env

# 2. Отредактировать .env - указать GIGACHAT_CREDENTIALS
nano .env

# 3. Запустить
docker compose up -d

# 4. Проверить
curl http://localhost:8000/health
```

Готово! API доступен на `http://localhost:8000`

## Локальный запуск (без Docker)

```bash
# Установить зависимости
uv sync

# Задать креды
export GIGACHAT_CREDENTIALS="your-credentials-here"
export LITELLM_MASTER_KEY="sk-1234"

# Запустить
uv run litellm --config config.yaml --port 8000
```

## Конфигурация

### Переменные окружения (.env)

```bash
# ОБЯЗАТЕЛЬНО: креды GigaChat
GIGACHAT_CREDENTIALS=your-credentials-here

# Scope API
# GIGACHAT_API_PERS - для физлиц
# GIGACHAT_API_B2B - для юрлиц
GIGACHAT_SCOPE=GIGACHAT_API_PERS

# Master key для API
LITELLM_MASTER_KEY=sk-1234

# Порт
LITELLM_PORT=8000
```

## Использование

### Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000",
    api_key="sk-1234"  # master_key из конфига
)

# Простой запрос
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "Привет!"}]
)
print(response.choices[0].message.content)

# Streaming
for chunk in client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "Расскажи анекдот"}],
    stream=True
):
    print(chunk.choices[0].delta.content or "", end="")

# Function Calling
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"}
            },
            "required": ["city"]
        }
    }
}]

response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "Какая погода в Москве?"}],
    tools=tools,
)

if response.choices[0].message.tool_calls:
    print(response.choices[0].message.tool_calls[0].function)

# Structured Output
from pydantic import BaseModel

class Answer(BaseModel):
    thinking: str
    answer: str

response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "2+2=?"}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": Answer.model_json_schema()
        }
    }
)
```

### cURL

```bash
curl http://localhost:8000/chat/completions \
  -H "Authorization: Bearer sk-1234" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gigachat-max",
    "messages": [{"role": "user", "content": "Привет!"}]
  }'
```

## Доступные модели

```bash
# Получить список моделей
curl http://localhost:8000/models \
  -H "Authorization: Bearer sk-1234"
```

Модели настраиваются в `config.yaml`.

## Трансформации

### Запросы (OpenAI → GigaChat)

| OpenAI | GigaChat |
|--------|----------|
| `tools` | `functions` |
| `tool_calls` | `function_call` |
| `role: tool` | `role: function` |
| `role: developer` | `role: system` |
| `max_completion_tokens` | `max_tokens` |
| `temperature: 0` | `top_p: 0` |

### Ответы (GigaChat → OpenAI)

| GigaChat | OpenAI |
|----------|--------|
| `function_call` | `tool_calls` |
| `finish_reason: function_call` | `finish_reason: tool_calls` |

## Работа с изображениями

```python
# Base64 изображение
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Что на картинке?"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
            }
        ]
    }]
)

# URL изображения
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Опиши это изображение"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.jpg"}
            }
        ]
    }]
)
```

**Лимиты GigaChat:**
- Максимум 2 изображения на сообщение
- Максимум 10 изображений на весь диалог
- Изображения автоматически загружаются в GigaChat и кешируются

## Ограничения

1. **Параллельные tool calls**: GigaChat поддерживает только один вызов функции за раз
2. **Embeddings**: Не реализовано (можно добавить)

## Структура файлов

```
litellm_gigachat/
├── Dockerfile            # Docker образ
├── docker-compose.yml    # Docker Compose конфигурация
├── .env.example          # Пример переменных окружения
├── config.yaml           # Конфиг LiteLLM Proxy
├── gigachat_handler.py   # Кастомный провайдер
└── README.md             # Документация
```

## Добавление в существующий конфиг LiteLLM

Если у вас уже есть конфиг LiteLLM, добавьте:

```yaml
model_list:
  - model_name: gigachat-max
    litellm_params:
      model: gigachat/GigaChat-Max
      api_key: os.environ/GIGACHAT_CREDENTIALS

litellm_settings:
  custom_provider_map:
    - provider: "gigachat"
      custom_handler: "path/to/gigachat_handler.gigachat_handler"
```
