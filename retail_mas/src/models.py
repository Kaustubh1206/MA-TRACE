"""Create the optional local chat models used by the CLI."""

from langchain_ollama import ChatOllama


def make_model(tag: str | None, base_url: str) -> ChatOllama | None:
    if not tag:
        return None
    return ChatOllama(model=tag, base_url=base_url, temperature=0, reasoning=False)
