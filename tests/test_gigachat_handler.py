"""
Tests for GigaChat LiteLLM Handler

Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock

import os

from gigachat_handler import GigaChatHandler, AttachmentProcessor
from gigachat.models import Embeddings

class TestTransformMessages:
    """Tests for message transformation (OpenAI -> GigaChat format)"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_simple_user_message(self, handler):
        """Basic user message should pass through"""
        messages = [{"role": "user", "content": "Hello"}]
        result = handler._transform_messages_sync(messages, None)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"

    def test_developer_role_to_system(self, handler):
        """Developer role should be converted to system"""
        messages = [{"role": "developer", "content": "You are helpful"}]
        result = handler._transform_messages_sync(messages, None)

        assert result[0]["role"] == "system"

    def test_system_after_first_becomes_user(self, handler):
        """System message after first position should become user"""
        messages = [
            {"role": "assistant", "content": "Response"},
            {"role": "system", "content": "Additional instruction"},
        ]
        result = handler._transform_messages_sync(messages, None)

        assert result[0]["role"] == "assistant"
        assert result[1]["role"] == "user"  # system after first becomes user

    def test_tool_role_to_function(self, handler):
        """Tool role should be converted to function"""
        messages = [{"role": "tool", "content": "result data"}]
        result = handler._transform_messages_sync(messages, None)

        assert result[0]["role"] == "function"

    def test_tool_calls_to_function_call(self, handler):
        """tool_calls should be converted to function_call"""
        messages = [{
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Moscow"}'
                }
            }]
        }]
        result = handler._transform_messages_sync(messages, None)

        assert "function_call" in result[0]
        assert result[0]["function_call"]["name"] == "get_weather"
        assert result[0]["function_call"]["arguments"] == {"city": "Moscow"}
        assert "tool_calls" not in result[0]

    def test_none_content_becomes_empty_string(self, handler):
        """None content should become empty string"""
        messages = [{"role": "assistant", "content": None}]
        result = handler._transform_messages_sync(messages, None)

        assert result[0]["content"] == ""

    def test_name_field_removed(self, handler):
        """name field should be removed (not supported by GigaChat)"""
        messages = [{"role": "user", "content": "Hi", "name": "John"}]
        result = handler._transform_messages_sync(messages, None)

        assert "name" not in result[0]


class TestTransformEmbeddings:

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_transform_embedding(self, handler: GigaChatHandler):
        """Basic embedding should pass through"""
        giga_response = Embeddings.validate({
            "data": [
                {
                    "embedding": [0.12345, 0.23453],
                    "usage": {
                        "prompt_tokens": 4,
                    },
                    "index": 0,
                    "object": "list",
                }, {
                    "embedding": [0.74832, 0.33531],
                    "usage": {
                        "prompt_tokens": 7,
                    },
                    "index": 1,
                    "object": "list",
                }
            ],
            "model": "Embeddings",
            "object": "list",
        })
        result = handler._transform_embedding(giga_response)

        # check result data
        assert result.model == "Embeddings"
        assert result.object == "list"
        assert result.data[0]["embedding"] == [0.12345, 0.23453]
        assert len(result.data) == 2

        # check usage
        assert result.usage is not None
        assert result.usage.prompt_tokens == result.usage.total_tokens == 11


class TestCollapseUserMessages:
    """Tests for collapsing consecutive user messages"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_no_collapse_single_message(self, handler):
        """Single message should not be changed"""
        messages = [{"role": "user", "content": "Hello"}]
        result = handler._collapse_user_messages(messages)

        assert len(result) == 1
        assert result[0]["content"] == "Hello"

    def test_collapse_consecutive_user_messages(self, handler):
        """Consecutive user messages should be collapsed"""
        messages = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
            {"role": "user", "content": "Third"},
        ]
        result = handler._collapse_user_messages(messages)

        assert len(result) == 1
        assert "First" in result[0]["content"]
        assert "Second" in result[0]["content"]
        assert "Third" in result[0]["content"]

    def test_no_collapse_with_assistant_between(self, handler):
        """Messages with assistant between should not be collapsed"""
        messages = [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Response"},
            {"role": "user", "content": "Second"},
        ]
        result = handler._collapse_user_messages(messages)

        assert len(result) == 3


class TestTransformToolsToFunctions:
    """Tests for tools -> functions conversion"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_none_tools_returns_none(self, handler):
        """None tools should return None"""
        result = handler._transform_tools_to_functions(None)
        assert result is None

    def test_empty_tools_returns_none(self, handler):
        """Empty tools list should return None"""
        result = handler._transform_tools_to_functions([])
        assert result is None

    def test_single_tool_conversion(self, handler):
        """Single tool should be converted correctly"""
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"]
                }
            }
        }]
        result = handler._transform_tools_to_functions(tools)

        assert len(result) == 1
        assert result[0].name == "get_weather"
        assert result[0].description == "Get weather for a city"

    def test_multiple_tools_conversion(self, handler):
        """Multiple tools should all be converted"""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "func1",
                    "description": "First function",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "func2",
                    "description": "Second function",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ]
        result = handler._transform_tools_to_functions(tools)

        assert len(result) == 2
        assert result[0].name == "func1"
        assert result[1].name == "func2"


class TestTransformParams:
    """Tests for parameter transformation"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_temperature_zero_becomes_top_p_zero(self, handler):
        """temperature=0 should become top_p=0"""
        params = {"temperature": 0}
        result, is_structured = handler._transform_params(params, "test123")

        assert "top_p" in result
        assert result["top_p"] == 0
        assert "temperature" not in result
        assert is_structured is False

    def test_temperature_positive_stays(self, handler):
        """Positive temperature should stay as temperature"""
        params = {"temperature": 0.7}
        result, _ = handler._transform_params(params, "test123")

        assert "temperature" in result
        assert result["temperature"] == 0.7

    def test_max_completion_tokens_to_max_tokens(self, handler):
        """max_completion_tokens should become max_tokens"""
        params = {"max_completion_tokens": 100}
        result, _ = handler._transform_params(params, "test123")

        assert "max_tokens" in result
        assert result["max_tokens"] == 100
        assert "max_completion_tokens" not in result

    def test_unsupported_params_removed(self, handler):
        """Unsupported params should be removed"""
        params = {
            "logprobs": True,
            "n": 2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "user": "test_user",
        }
        result, _ = handler._transform_params(params, "test123")

        assert "logprobs" not in result
        assert "n" not in result
        assert "presence_penalty" not in result
        assert "frequency_penalty" not in result
        assert "user" not in result

    def test_response_format_json_schema_creates_function(self, handler):
        """response_format with json_schema should create virtual function"""
        params = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "result": {"type": "string"}
                        }
                    }
                }
            }
        }
        result, is_structured = handler._transform_params(params, "test123")

        # Should create structured output function
        assert is_structured is True
        assert "_structured_output_function" in result
        assert result["_structured_output_function"].name == "answer"
        # Should set function_call to force calling
        assert "function_call" in result
        assert result["function_call"]["name"] == "answer"
        # Should track the request
        assert "test123" in handler._structured_output_requests

    def test_response_format_json_object_passes_through(self, handler):
        """response_format with json_object should pass through"""
        params = {
            "response_format": {
                "type": "json_object"
            }
        }
        result, is_structured = handler._transform_params(params, "test123")

        assert is_structured is False
        assert "response_format" in result
        assert result["response_format"]["type"] == "json_object"


class TestTransformResponse:
    """Tests for response transformation (GigaChat -> OpenAI format)"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_simple_response(self, handler):
        """Simple text response should be transformed correctly"""
        giga_response = Mock()
        giga_response.dict.return_value = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Hello!"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }

        result = handler._transform_response(giga_response, "GigaChat-Max", "test123")

        assert result.choices[0].message.content == "Hello!"
        assert result.choices[0].finish_reason == "stop"
        assert result.usage.total_tokens == 15

    def test_function_call_response(self, handler):
        """Function call response should be converted to tool_calls"""
        giga_response = Mock()
        giga_response.dict.return_value = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "function_call": {
                        "name": "get_weather",
                        "arguments": {"city": "Moscow"}
                    }
                },
                "finish_reason": "function_call"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }

        result = handler._transform_response(giga_response, "GigaChat-Max", "test123")

        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1
        assert result.choices[0].message.tool_calls[0]["function"]["name"] == "get_weather"

    def test_structured_output_response(self, handler):
        """Structured output response should convert function_call to content"""
        # Mark this as a structured output request
        handler._structured_output_requests["test123"] = "answer"

        giga_response = Mock()
        giga_response.dict.return_value = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "function_call": {
                        "name": "answer",
                        "arguments": {"result": "The answer is 42", "confidence": 0.95}
                    }
                },
                "finish_reason": "function_call"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }

        result = handler._transform_response(giga_response, "GigaChat-Max", "test123")

        # Should be stop, not tool_calls
        assert result.choices[0].finish_reason == "stop"
        # Should have content with JSON, not tool_calls
        assert result.choices[0].message.tool_calls is None
        content = result.choices[0].message.content
        assert "The answer is 42" in content
        assert "0.95" in content
        # Should cleanup tracking
        assert "test123" not in handler._structured_output_requests


class TestGetClient:
    """Tests for client creation and caching"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    @patch('gigachat_handler.GigaChat')
    @patch.dict(os.environ, {"GIGACHAT_SCOPE": "GIGACHAT_API_PERS", "GIGACHAT_VERIFY_SSL_CERTS": "False"})
    def test_client_created_with_credentials(self, mock_gigachat, handler):
        """Client should be created with credentials"""
        handler._get_client(api_key="test_credentials")

        mock_gigachat.assert_called_once()
        call_kwargs = mock_gigachat.call_args[1]
        assert call_kwargs["credentials"] == "test_credentials"
        assert call_kwargs["scope"] == "GIGACHAT_API_PERS"

    @patch('gigachat_handler.GigaChat')
    @patch.dict(os.environ, {"GIGACHAT_SCOPE": "GIGACHAT_API_PERS", "GIGACHAT_VERIFY_SSL_CERTS": "False"})
    def test_client_cached(self, mock_gigachat, handler):
        """Same client should be returned for same credentials"""
        handler._get_client(api_key="test_credentials")
        handler._get_client(api_key="test_credentials")

        # Should only create one client
        assert mock_gigachat.call_count == 1

    @patch('gigachat_handler.GigaChat')
    @patch.dict(os.environ, {"GIGACHAT_SCOPE": "GIGACHAT_API_B2B", "GIGACHAT_VERIFY_SSL_CERTS": "False"})
    def test_client_uses_env_scope(self, mock_gigachat, handler):
        """Client should use GIGACHAT_SCOPE from environment"""
        handler._get_client(api_key="test_credentials")

        call_kwargs = mock_gigachat.call_args[1]
        assert call_kwargs["scope"] == "GIGACHAT_API_B2B"

    @patch('gigachat_handler.GigaChat')
    @patch.dict(os.environ, {"GIGACHAT_SCOPE": "GIGACHAT_API_PERS", "GIGACHAT_VERIFY_SSL_CERTS": "False"})
    def test_giga_cred_prefix_parsing(self, mock_gigachat, handler):
        """giga-cred- prefix should be parsed correctly"""
        handler._get_client(api_key="giga-cred-my_credentials:GIGACHAT_API_CORP")

        call_kwargs = mock_gigachat.call_args[1]
        assert call_kwargs["credentials"] == "my_credentials"
        assert call_kwargs["scope"] == "GIGACHAT_API_CORP"

    @patch('gigachat_handler.GigaChat')
    @patch.dict(os.environ, {"GIGACHAT_SCOPE": "GIGACHAT_API_PERS", "GIGACHAT_VERIFY_SSL_CERTS": "False"})
    def test_giga_auth_prefix_parsing(self, mock_gigachat, handler):
        """giga-auth- prefix should be parsed as access token"""
        handler._get_client(api_key="giga-auth-jwt_token_here")

        call_kwargs = mock_gigachat.call_args[1]
        assert call_kwargs["access_token"] == "jwt_token_here"


class TestAttachmentProcessor:
    """Tests for image/file upload processing"""

    @pytest.fixture
    def mock_giga_client(self):
        client = Mock()
        client.aupload_file = AsyncMock()
        client.upload_file = Mock()
        return client

    @pytest.fixture
    def processor(self, mock_giga_client):
        return AttachmentProcessor(mock_giga_client)

    def test_cache_hit(self, processor):
        """Cached file_id should be returned without upload"""
        # Pre-populate cache
        import hashlib
        url = "http://example.com/image.jpg"
        url_hash = hashlib.sha256(url.encode()).hexdigest()
        processor.cache[url_hash] = "cached_file_id"

        result = processor.upload_file_sync(url)

        assert result == "cached_file_id"
        # upload_file should not be called
        processor.giga.upload_file.assert_not_called()

    @patch('gigachat_handler.httpx.get')
    def test_url_download_and_upload(self, mock_get, processor):
        """URL image should be downloaded and uploaded"""
        mock_response = Mock()
        mock_response.headers = {"content-type": "image/jpeg"}
        mock_response.content = b"fake_image_data"
        mock_get.return_value = mock_response

        mock_file = Mock()
        mock_file.id_ = "uploaded_file_id"
        processor.giga.upload_file.return_value = mock_file

        result = processor.upload_file_sync("http://example.com/image.jpg")

        assert result == "uploaded_file_id"
        mock_get.assert_called_once()
        processor.giga.upload_file.assert_called_once()

    def test_base64_upload(self, processor):
        """Base64 image should be decoded and uploaded"""
        mock_file = Mock()
        mock_file.id_ = "uploaded_file_id"
        processor.giga.upload_file.return_value = mock_file

        # Small valid base64 image data
        base64_url = "data:image/png;base64,iVBORw0KGgo="

        result = processor.upload_file_sync(base64_url)

        assert result == "uploaded_file_id"
        processor.giga.upload_file.assert_called_once()


class TestIntegration:
    """Integration tests for full request/response flow"""

    @pytest.fixture
    def handler(self):
        return GigaChatHandler()

    def test_full_message_transformation_flow(self, handler):
        """Test complete message transformation with various message types"""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "What is weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Moscow"}'
                    }
                }]
            },
            {"role": "tool", "content": '{"temp": 20}'},
            {"role": "assistant", "content": "The temperature is 20 degrees"},
        ]

        result = handler._transform_messages_sync(messages, None)

        # Verify all messages transformed
        assert len(result) == 5
        # System stays system (first position)
        assert result[0]["role"] == "system"
        # Tool becomes function
        assert result[3]["role"] == "function"
        # tool_calls converted to function_call
        assert "function_call" in result[2]
        assert "tool_calls" not in result[2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
