"""
LLM Provider Abstraction

This module provides a unified interface for working with different LLM providers
(OpenAI and Anthropic) throughout the workshop. It allows easy switching between
providers and consistent configuration.
"""

import os
from typing import Literal, Optional
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel


def get_llm(
    provider: Optional[Literal["anthropic", "openai"]] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs
) -> BaseChatModel:
    """
    Get an LLM instance with the specified provider.

    This function abstracts away provider-specific details and allows easy
    switching between OpenAI and Anthropic models.

    Args:
        provider: Which LLM provider to use. If None, uses DEFAULT_LLM_PROVIDER env var.
                 Options: "anthropic" or "openai"
        model: Specific model name. If None, uses provider default.
        temperature: Sampling temperature (0-1). Default: 0.7
        **kwargs: Additional provider-specific arguments

    Returns:
        BaseChatModel: Configured LLM instance

    Raises:
        ValueError: If provider is invalid or API key is missing

    Examples:
        >>> # Use default provider (from .env)
        >>> llm = get_llm()

        >>> # Explicitly use Anthropic
        >>> llm = get_llm(provider="anthropic")

        >>> # Use OpenAI with specific model
        >>> llm = get_llm(provider="openai", model="gpt-3.5-turbo")

        >>> # Lower temperature for more deterministic outputs
        >>> llm = get_llm(temperature=0.2)
    """
    # Determine provider
    if provider is None:
        provider = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic")

    # Validate provider
    if provider not in ["anthropic", "openai"]:
        raise ValueError(
            f"Invalid provider '{provider}'. Must be 'anthropic' or 'openai'"
        )

    # Get provider-specific LLM
    if provider == "anthropic":
        return _get_anthropic_llm(model, temperature, **kwargs)
    else:
        return _get_openai_llm(model, temperature, **kwargs)


def _get_anthropic_llm(
    model: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs
) -> ChatAnthropic:
    """
    Get an Anthropic Claude model instance.

    Args:
        model: Model name. Defaults to ANTHROPIC_MODEL env var or claude-3-5-sonnet
        temperature: Sampling temperature
        **kwargs: Additional ChatAnthropic parameters

    Returns:
        ChatAnthropic: Configured Claude model

    Raises:
        ValueError: If ANTHROPIC_API_KEY is not set
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found in environment. "
            "Please set it in your .env file or export it."
        )

    # Default model
    if model is None:
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")

    return ChatAnthropic(
        model=model,
        api_key=api_key,
        temperature=temperature,
        **kwargs
    )


def _get_openai_llm(
    model: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs
) -> ChatOpenAI:
    """
    Get an OpenAI GPT model instance.

    Args:
        model: Model name. Defaults to OPENAI_MODEL env var or gpt-4
        temperature: Sampling temperature
        **kwargs: Additional ChatOpenAI parameters

    Returns:
        ChatOpenAI: Configured GPT model

    Raises:
        ValueError: If OPENAI_API_KEY is not set
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment. "
            "Please set it in your .env file or export it."
        )

    # Default model
    if model is None:
        model = os.getenv("OPENAI_MODEL", "gpt-4")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
        **kwargs
    )


def get_model_info(provider: Optional[str] = None) -> dict:
    """
    Get information about the configured model.

    Args:
        provider: Provider to get info for. If None, uses default.

    Returns:
        dict: Model information including name, pricing, and capabilities

    Examples:
        >>> info = get_model_info()
        >>> print(f"Using {info['model']} from {info['provider']}")
    """
    if provider is None:
        provider = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic")

    if provider == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return {
            "provider": "anthropic",
            "model": model,
            "pricing": {
                "input": "$3 per million tokens",
                "output": "$15 per million tokens"
            },
            "context_window": 200000,
            "max_output": 8192
        }
    else:
        model = os.getenv("OPENAI_MODEL", "gpt-4")
        # Pricing varies by model
        if "gpt-4" in model.lower():
            pricing = {
                "input": "$10 per million tokens",
                "output": "$30 per million tokens"
            }
        else:  # gpt-3.5-turbo
            pricing = {
                "input": "$0.50 per million tokens",
                "output": "$1.50 per million tokens"
            }

        return {
            "provider": "openai",
            "model": model,
            "pricing": pricing,
            "context_window": 128000 if "gpt-4" in model else 16385,
            "max_output": 4096
        }


# Cost calculation helpers
def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    provider: Optional[str] = None,
    model: Optional[str] = None
) -> float:
    """
    Calculate the cost of an LLM call.

    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        provider: LLM provider. If None, uses default.
        model: Specific model. If None, uses default for provider.

    Returns:
        float: Cost in USD

    Examples:
        >>> cost = calculate_cost(1000, 500)
        >>> print(f"Cost: ${cost:.4f}")
    """
    if provider is None:
        provider = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic")

    if provider == "anthropic":
        # Claude 3.5 Sonnet pricing
        input_cost_per_million = 3.0
        output_cost_per_million = 15.0
    else:
        if model is None:
            model = os.getenv("OPENAI_MODEL", "gpt-4")

        if "gpt-4" in model.lower():
            input_cost_per_million = 10.0
            output_cost_per_million = 30.0
        else:  # gpt-3.5-turbo
            input_cost_per_million = 0.5
            output_cost_per_million = 1.5

    input_cost = (input_tokens / 1_000_000) * input_cost_per_million
    output_cost = (output_tokens / 1_000_000) * output_cost_per_million

    return input_cost + output_cost


if __name__ == "__main__":
    # Example usage
    from dotenv import load_dotenv
    load_dotenv()

    print("Testing LLM providers...\n")

    # Test default provider
    try:
        llm = get_llm()
        info = get_model_info()
        print(f"✅ Default provider: {info['provider']}")
        print(f"   Model: {info['model']}")
        print(f"   Input pricing: {info['pricing']['input']}")

        # Test invocation
        response = llm.invoke("Say 'Hello from workshop!'")
        print(f"   Test response: {response.content}\n")

    except Exception as e:
        print(f"❌ Error with default provider: {e}\n")

    # Show cost calculation
    print("Cost calculation example:")
    cost = calculate_cost(input_tokens=1000, output_tokens=500)
    print(f"   1000 input + 500 output tokens = ${cost:.4f}")
