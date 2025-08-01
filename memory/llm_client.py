import json
import logging
import os
from typing import Dict, List, Optional

import litellm

from .utils import extract_json

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TOP_P = 0.1
API_KEY = os.getenv("API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

logger = logging.getLogger(__name__)


class litellm_client:
    """LiteLLM client for generating responses."""

    def __init__(self, config=None, require_function_calling=True):
        """Initialize the LiteLLM client.

        Args:
            config: Optional config object with model, temperature, max_tokens, top_p, api_key, and openai_base_url attributes
            require_function_calling: Whether to require function calling support (default: True)
        """
        self.model = DEFAULT_MODEL
        self.temperature = DEFAULT_TEMPERATURE
        self.max_tokens = DEFAULT_MAX_TOKENS
        self.top_p = DEFAULT_TOP_P
        self.supports_functions = False

        if config:
            self.model = getattr(config, "model", DEFAULT_MODEL)
            self.temperature = getattr(config, "temperature", DEFAULT_TEMPERATURE)
            self.max_tokens = getattr(config, "max_tokens", DEFAULT_MAX_TOKENS)
            self.top_p = getattr(config, "top_p", DEFAULT_TOP_P)
            api_key = getattr(config, "api_key", API_KEY)
            self.openai_base_url = getattr(config, "openai_base_url", OPENAI_BASE_URL)
        else:
            api_key = API_KEY
            self.openai_base_url = OPENAI_BASE_URL

        # Configure litellm with API key and base URL
        if api_key:
            litellm.api_key = api_key

        if self.openai_base_url and self.openai_base_url != "https://api.openai.com/v1":
            litellm.api_base = self.openai_base_url

        # Disable cost calculation to avoid warnings for custom models
        litellm.suppress_debug_info = True
        litellm.turn_off_message_logging = (
            False  # Keep message logging but disable cost warnings
        )

        # Check function calling support with proper provider prefix
        model_with_provider = self._get_model_with_provider(
            self.model, self.openai_base_url
        )

        # Override litellm's function calling detection for known Groq models that support it
        if self._get_provider_name(self.openai_base_url) == "groq":
            # Known Groq models that support function calling
            groq_function_calling_models = [
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "gemma2-9b-it",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "meta-llama/llama-4-maverick-17b-128e-instruct",
                "deepseek-r1-distill-llama-70b",
                "moonshotai/kimi-k2-instruct",
            ]
            self.supports_functions = any(
                model in self.model for model in groq_function_calling_models
            )
        elif self._get_provider_name(self.openai_base_url) == "vllm":
            self.supports_functions = True
        else:
            self.supports_functions = litellm.supports_function_calling(
                model_with_provider
            )

        if require_function_calling and not self.supports_functions:
            raise ValueError(
                f"Model '{model_with_provider}' in litellm does not support function calling."
            )

    def _get_provider_name(self, base_url: str = None) -> str:
        """Extract provider name from API base URL or default to 'openai'"""
        if not base_url:
            base_url = getattr(litellm, "api_base", "https://api.openai.com/v1")

        if "groq" in base_url.lower():
            return "groq"
        elif "ollama" in base_url.lower():
            return "ollama"
        elif "anthropic" in base_url.lower():
            return "anthropic"
        elif "modal.run" in base_url.lower() or "vllm" in base_url.lower():
            return "vllm"
        else:
            return "openai"

    def _get_model_with_provider(self, model: str, base_url: str = None) -> str:
        """Add provider prefix to model name if needed"""
        provider = self._get_provider_name(base_url)

        # If the model already has a provider prefix, return as is
        if "/" in model and any(
            provider_prefix in model
            for provider_prefix in ["groq/", "ollama/", "anthropic/", "openai/"]
        ):
            return model

        # For VLLM endpoints, always use openai/ prefix regardless of model name structure
        if provider == "vllm":
            return f"openai/{model}"
        elif provider == "groq" or any(
            pattern in model.lower() for pattern in ["llama", "mixtral", "gemma"]
        ):
            return f"groq/{model}"
        elif provider == "ollama":
            return f"ollama/{model}"
        elif provider == "anthropic" or model.startswith("claude"):
            return f"anthropic/{model}"
        else:
            return model

    def _parse_response(self, response, tools):
        """
        Process the response based on whether tools are used or not.

        Args:
            response: The raw response from API.
            tools: The list of tools provided in the request.

        Returns:
            str or dict: The processed response.
        """
        if tools:
            processed_response = {
                "content": response.choices[0].message.content,
                "tool_calls": [],
            }

            if (
                hasattr(response.choices[0].message, "tool_calls")
                and response.choices[0].message.tool_calls
            ):
                for tool_call in response.choices[0].message.tool_calls:
                    try:
                        # Try to parse the arguments as JSON
                        arguments_str = extract_json(tool_call.function.arguments)
                        arguments = json.loads(arguments_str)

                        processed_response["tool_calls"].append(
                            {
                                "name": tool_call.function.name,
                                "arguments": arguments,
                            }
                        )
                    except (json.JSONDecodeError, ValueError, TypeError) as e:
                        logger.error(f"Error parsing tool call arguments: {e}")
                        logger.error(f"Raw arguments: {tool_call.function.arguments}")
                        # Skip this tool call if arguments can't be parsed
                        continue

            return processed_response
        else:
            return response.choices[0].message.content

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        response_format=None,
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
    ):
        """
        Generate a response based on the given messages using LiteLLM.

        Args:
            messages (list): List of message dicts containing 'role' and 'content'.
            response_format (str or object, optional): Format of the response. Defaults to None.
            tools (list, optional): List of tools that the model can call. Defaults to None.
            tool_choice (str, optional): Tool choice method. Defaults to "auto".

        Returns:
            str or dict: The generated response.
        """
        # Get the model with proper provider prefix
        model_with_provider = self._get_model_with_provider(
            self.model, self.openai_base_url
        )

        params = {
            "model": model_with_provider,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }

        if response_format:
            params["response_format"] = response_format
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice

        response = litellm.completion(**params)
        return self._parse_response(response, tools)
