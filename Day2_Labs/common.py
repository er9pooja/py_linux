"""Shared Azure AI Foundry settings for OpenAI-compatible v1 endpoints.

.env must contain:
AZURE_AI_ENDPOINT=https://RESOURCE.openai.azure.com/openai/v1/
AZURE_AI_API_KEY=...
AZURE_AI_DEPLOYMENT=gpt-5.2-1
"""
import os
import warnings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
warnings.filterwarnings("ignore", message=".*langchain-community.*")


def get_settings():
    endpoint = os.getenv("AZURE_AI_ENDPOINT")
    api_key = os.getenv("AZURE_AI_API_KEY")
    deployment = os.getenv("AZURE_AI_DEPLOYMENT")

    missing = [
        name for name, value in {
            "AZURE_AI_ENDPOINT": endpoint,
            "AZURE_AI_API_KEY": api_key,
            "AZURE_AI_DEPLOYMENT": deployment,
        }.items() if not value
    ]
    if missing:
        raise ValueError("Missing .env settings: " + ", ".join(missing))
    return endpoint, api_key, deployment


def get_client():
    """Plain OpenAI SDK client for the Azure v1 endpoint (Day 1 Modules 1-3). model= is the deployment name."""
    from openai import OpenAI

    endpoint, api_key, deployment = get_settings()
    return OpenAI(base_url=endpoint, api_key=api_key), deployment


def get_llm():
    """LangChain / LangGraph model."""
    endpoint, api_key, deployment = get_settings()
    return ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)


def get_crewai_llm():
    """CrewAI model: same Azure deployment, same v1 endpoint."""
    from crewai import LLM

    endpoint, api_key, deployment = get_settings()
    return LLM(model=f"openai/{deployment}", base_url=endpoint, api_key=api_key)
