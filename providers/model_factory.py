"""
Build any LangChain chat model from:
  provider: "anthropic" | "google" | "openai" | "mistral"
  model:    e.g. "claude-sonnet-4-20250514", "gemini-1.5-pro", "gpt-4o"
  api_key:  raw API key string
"""
from langchain_core.language_models import BaseChatModel


def build_model(provider: str, model: str, api_key: str) -> BaseChatModel:
    provider = provider.lower().strip()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, api_key=api_key, temperature=0)

    if provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, api_key=api_key, temperature=0)

    if provider in ("mistral", "mistralai"):
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=model, api_key=api_key, temperature=0)

    raise ValueError(
        f"Unknown provider '{provider}'. Supported: anthropic, google, openai, mistral"
    )
