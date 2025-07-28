import json
import os
from typing import Dict, List, Optional

import litellm

from utils import extract_json

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TOP_P = 0.1
API_KEY = os.getenv("API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")


class litellm_client:
    """LiteLLM client for generating responses."""

    def __init__(self, config=None):
        """Initialize the LiteLLM client.

        Args:
            config: Optional config object with model, temperature, max_tokens, top_p, api_key, and openai_base_url attributes
        """
        self.model = DEFAULT_MODEL
        self.temperature = DEFAULT_TEMPERATURE
        self.max_tokens = DEFAULT_MAX_TOKENS
        self.top_p = DEFAULT_TOP_P

        if config:
            self.model = getattr(config, "model", DEFAULT_MODEL)
            self.temperature = getattr(config, "temperature", DEFAULT_TEMPERATURE)
            self.max_tokens = getattr(config, "max_tokens", DEFAULT_MAX_TOKENS)
            self.top_p = getattr(config, "top_p", DEFAULT_TOP_P)
            api_key = getattr(config, "api_key", API_KEY)
            openai_base_url = getattr(config, "openai_base_url", OPENAI_BASE_URL)
        else:
            api_key = API_KEY
            openai_base_url = OPENAI_BASE_URL

        # Configure litellm with API key and base URL
        if api_key:
            litellm.api_key = api_key

        if openai_base_url and openai_base_url != "https://api.openai.com/v1":
            litellm.api_base = openai_base_url

        if not litellm.supports_function_calling(self.model):
            raise ValueError(
                f"Model '{self.model}' in litellm does not support function calling."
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
        else:
            return "openai"

    def _get_model_with_provider(self, model: str, base_url: str = None) -> str:
        """Add provider prefix to model name if needed"""
        provider = self._get_provider_name(base_url)

        if "/" in model:
            return model

        if provider == "groq" or any(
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

            if response.choices[0].message.tool_calls:
                for tool_call in response.choices[0].message.tool_calls:
                    processed_response["tool_calls"].append(
                        {
                            "name": tool_call.function.name,
                            "arguments": json.loads(
                                extract_json(tool_call.function.arguments)
                            ),
                        }
                    )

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
        model_with_provider = self._get_model_with_provider(self.model)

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
