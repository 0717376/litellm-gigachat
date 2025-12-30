# GigaChat Provider for LiteLLM

Custom GigaChat provider for LiteLLM Proxy. Use GigaChat models through a unified OpenAI-compatible API.

[Русская версия](README.ru.md)

## Features

- **Full format transformation**: OpenAI <-> GigaChat
- **Function Calling / Tools**: `tools` -> `functions` and back
- **Structured Output**: `response_format` with JSON Schema support
- **Streaming**: sync and async
- **Images**: base64 and URL, auto-upload to GigaChat
- **Embeddings**: text embeddings support
- **OAuth**: automatic token management

## Quick Start (Docker)

```bash
# 1. Copy .env
cp .env.example .env

# 2. Edit .env - set GIGACHAT_CREDENTIALS
nano .env

# 3. Run
docker compose up -d

# 4. Test
curl http://localhost:8000/health
```

API available at `http://localhost:8000`

## Local Setup (without Docker)

```bash
# Install dependencies
uv sync

# Set credentials
export GIGACHAT_CREDENTIALS="your-credentials-here"
export LITELLM_MASTER_KEY="sk-1234"

# Run
uv run litellm --config config.yaml --port 8000
```

## Configuration

### Environment Variables (.env)

```bash
# REQUIRED: GigaChat credentials
# Get from: https://developers.sber.ru/studio/
GIGACHAT_CREDENTIALS=your-credentials-here

# API Scope
# GIGACHAT_API_PERS - personal (default)
# GIGACHAT_API_B2B - business
GIGACHAT_SCOPE=GIGACHAT_API_PERS

# Master key for API
LITELLM_MASTER_KEY=sk-1234
```

## Usage

### Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000",
    api_key="sk-1234"
)

# Simple request
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

# Streaming
for chunk in client.chat.completions.create(
    model="gigachat-max",
    messages=[{"role": "user", "content": "Tell me a joke"}],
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
    messages=[{"role": "user", "content": "What's the weather in Moscow?"}],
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
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Transformations

### Requests (OpenAI -> GigaChat)

| OpenAI | GigaChat |
|--------|----------|
| `tools` | `functions` |
| `tool_calls` | `function_call` |
| `role: tool` | `role: function` |
| `role: developer` | `role: system` |
| `max_completion_tokens` | `max_tokens` |
| `temperature: 0` | `top_p: 0` |
| `response_format: json_schema` | virtual function call |

### Responses (GigaChat -> OpenAI)

| GigaChat | OpenAI |
|----------|--------|
| `function_call` | `tool_calls` |
| `finish_reason: function_call` | `finish_reason: tool_calls` |

## Images

```python
# Base64 image
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
            }
        ]
    }]
)

# URL image
response = client.chat.completions.create(
    model="gigachat-max",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.jpg"}
            }
        ]
    }]
)
```

**GigaChat limits:**
- Max 2 images per message
- Max 10 images per conversation
- Images are automatically uploaded and cached

## Limitations

1. **Parallel tool calls**: GigaChat supports only one function call at a time
2. **Structured output**: Emulated via function calling (GigaChat doesn't support `json_schema` natively)

## GigaChat API Documentation

https://developers.sber.ru/docs/ru/gigachat/api/overview

## License

MIT
