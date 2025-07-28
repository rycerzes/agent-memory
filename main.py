"""
conversational agent
"""

import os
import time
from typing import List, Optional, Dict, Any, Union, AsyncGenerator
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import litellm
from dotenv import load_dotenv
import json

from config import LlmConfig

load_dotenv()

# Initialize LLM configuration
llm_config = LlmConfig(
    model=os.getenv("DEFAULT_MODEL", "gpt-3.5-turbo"),
    api_key=os.getenv("API_KEY"),
    openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    temperature=float(os.getenv("TEMPERATURE", "0.7")),
    max_tokens=int(os.getenv("MAX_TOKENS", "2000")),
    top_p=float(os.getenv("TOP_P", "1.0")),
    top_k=int(os.getenv("TOP_K", "1")),
    enable_vision=os.getenv("ENABLE_VISION", "false").lower() == "true",
    vision_details=os.getenv("VISION_DETAILS", "auto")
)

AVAILABLE_MODELS = os.getenv("AVAILABLE_MODELS", llm_config.model).split(",")

if llm_config.api_key:
    litellm.api_key = llm_config.api_key
if llm_config.openai_base_url != "https://api.openai.com/v1":
    litellm.api_base = llm_config.openai_base_url

app = FastAPI()


class Message(BaseModel):
    role: str = Field(..., description="The role of the message author")
    content: str = Field(..., description="The content of the message")
    name: Optional[str] = Field(None, description="The name of the author")


class ChatCompletionRequest(BaseModel):
    model: str = Field(
        default_factory=lambda: llm_config.model, description="The model to use"
    )
    messages: List[Message] = Field(
        ..., description="The messages for the conversation"
    )
    temperature: Optional[float] = Field(
        llm_config.temperature, ge=0, le=2, description="Sampling temperature"
    )
    max_tokens: Optional[int] = Field(
        llm_config.max_tokens, ge=1, description="Maximum tokens to generate"
    )
    stream: Optional[bool] = Field(False, description="Whether to stream responses")
    top_p: Optional[float] = Field(
        llm_config.top_p, ge=0, le=1, description="Nucleus sampling parameter"
    )
    frequency_penalty: Optional[float] = Field(
        0.0, ge=-2, le=2, description="Frequency penalty"
    )
    presence_penalty: Optional[float] = Field(
        0.0, ge=-2, le=2, description="Presence penalty"
    )
    stop: Optional[Union[str, List[str]]] = Field(None, description="Stop sequences")


class ChatCompletionChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[Dict[str, int]] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[Dict[str, Any]]


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]


def get_provider_name() -> str:
    """Extract provider name from API base URL or default to 'openai'"""
    if "groq" in llm_config.openai_base_url.lower():
        return "groq"
    elif "ollama" in llm_config.openai_base_url.lower():
        return "ollama"
    elif "anthropic" in llm_config.openai_base_url.lower():
        return "anthropic"
    else:
        return "openai"


def get_model_with_provider(model: str) -> str:
    """Add provider prefix to model name if needed"""
    provider = get_provider_name()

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


@app.get("/")
async def root():
    return {
        "message": "Memory Agent",
        "provider": get_provider_name(),
        "api_base": llm_config.openai_base_url,
        "available_models": AVAILABLE_MODELS,
        "config": {
            "model": llm_config.model,
            "temperature": llm_config.temperature,
            "max_tokens": llm_config.max_tokens,
            "top_p": llm_config.top_p,
            "top_k": llm_config.top_k,
            "enable_vision": llm_config.enable_vision
        }
    }


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models():
    """List available models"""
    models = []
    provider = get_provider_name()

    for model_id in AVAILABLE_MODELS:
        model_id = model_id.strip()
        models.append(
            ModelInfo(id=model_id, created=int(time.time()), owned_by=provider)
        )

    return ModelsResponse(data=models)


@app.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest):
    """Create a chat completion"""
    try:
        messages = [
            {"role": msg.role, "content": msg.content} for msg in request.messages
        ]

        model_with_provider = get_model_with_provider(request.model)

        kwargs = {
            "model": model_with_provider,
            "messages": messages,
            "temperature": request.temperature,
            "stream": request.stream,
            "top_p": request.top_p,
        }

        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        if request.stop:
            kwargs["stop"] = request.stop
        if request.frequency_penalty:
            kwargs["frequency_penalty"] = request.frequency_penalty
        if request.presence_penalty:
            kwargs["presence_penalty"] = request.presence_penalty

        if request.stream:
            return StreamingResponse(
                stream_chat_completion(kwargs), media_type="text/plain"
            )
        else:
            response = litellm.completion(**kwargs)

            completion_id = f"chatcmpl-{uuid4().hex[:8]}"

            choices = []
            for i, choice in enumerate(response.choices):
                choices.append(
                    ChatCompletionChoice(
                        index=i,
                        message=Message(
                            role=choice.message.role, content=choice.message.content
                        ),
                        finish_reason=choice.finish_reason,
                    )
                )

            usage = None
            if hasattr(response, "usage") and response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            return ChatCompletionResponse(
                id=completion_id,
                created=int(time.time()),
                model=request.model,
                choices=choices,
                usage=usage,
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def stream_chat_completion(kwargs: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """Stream chat completion responses"""
    try:
        completion_id = f"chatcmpl-{uuid4().hex[:8]}"
        created = int(time.time())

        response = litellm.completion(**kwargs)

        for chunk in response:
            if hasattr(chunk, "choices") and chunk.choices:
                choice = chunk.choices[0]

                delta = {}
                if hasattr(choice, "delta"):
                    if hasattr(choice.delta, "role") and choice.delta.role:
                        delta["role"] = choice.delta.role
                    if hasattr(choice.delta, "content") and choice.delta.content:
                        delta["content"] = choice.delta.content

                chunk_data = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=kwargs["model"],
                    choices=[
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": getattr(choice, "finish_reason", None),
                        }
                    ],
                )

                yield f"data: {chunk_data.model_dump_json()}\n\n"

        final_chunk = ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=kwargs["model"],
            choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
        )
        yield f"data: {final_chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        error_chunk = {"error": {"message": str(e), "type": "server_error"}}
        yield f"data: {json.dumps(error_chunk)}\n\n"


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": int(time.time())}


@app.get("/v1/config")
async def get_config():
    """Get current LLM configuration"""
    return {
        "model": llm_config.model,
        "temperature": llm_config.temperature,
        "max_tokens": llm_config.max_tokens,
        "top_p": llm_config.top_p,
        "top_k": llm_config.top_k,
        "enable_vision": llm_config.enable_vision,
        "vision_details": llm_config.vision_details,
        "api_base": llm_config.openai_base_url,
        "provider": get_provider_name()
    }


class ConfigUpdateRequest(BaseModel):
    model: Optional[str] = None
    temperature: Optional[float] = Field(None, ge=0, le=2)
    max_tokens: Optional[int] = Field(None, ge=1)
    top_p: Optional[float] = Field(None, ge=0, le=1)
    top_k: Optional[int] = Field(None, ge=1)
    enable_vision: Optional[bool] = None
    vision_details: Optional[str] = None


@app.patch("/v1/config")
async def update_config(config_update: ConfigUpdateRequest):
    """Update LLM configuration"""
    global llm_config
    
    if config_update.model is not None:
        llm_config.model = config_update.model
    if config_update.temperature is not None:
        llm_config.temperature = config_update.temperature
    if config_update.max_tokens is not None:
        llm_config.max_tokens = config_update.max_tokens
    if config_update.top_p is not None:
        llm_config.top_p = config_update.top_p
    if config_update.top_k is not None:
        llm_config.top_k = config_update.top_k
    if config_update.enable_vision is not None:
        llm_config.enable_vision = config_update.enable_vision
    if config_update.vision_details is not None:
        llm_config.vision_details = config_update.vision_details
    
    return {
        "message": "Configuration updated successfully",
        "config": {
            "model": llm_config.model,
            "temperature": llm_config.temperature,
            "max_tokens": llm_config.max_tokens,
            "top_p": llm_config.top_p,
            "top_k": llm_config.top_k,
            "enable_vision": llm_config.enable_vision,
            "vision_details": llm_config.vision_details
        }
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
