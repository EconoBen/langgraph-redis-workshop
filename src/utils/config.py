"""
Configuration and Setup Utilities

This module provides configuration loading and setup verification
for the workshop environment.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple
from dotenv import load_dotenv


def load_config(env_file: Optional[str] = None) -> Dict[str, str]:
    """
    Load environment configuration from .env file.

    Args:
        env_file: Path to .env file. If None, searches for .env in current
                 directory and parent directories.

    Returns:
        Dict[str, str]: Environment configuration

    Examples:
        >>> config = load_config()
        >>> provider = config.get("DEFAULT_LLM_PROVIDER", "anthropic")
    """
    # Find .env file
    if env_file is None:
        # Search in current directory and up
        current = Path.cwd()
        while current != current.parent:
            env_path = current / ".env"
            if env_path.exists():
                env_file = str(env_path)
                break
            current = current.parent

    # Load environment variables
    if env_file and Path(env_file).exists():
        load_dotenv(env_file)
        print(f"✅ Loaded configuration from {env_file}")
    else:
        load_dotenv()  # Try to load from default locations

    # Return relevant config
    config = {
        "DEFAULT_LLM_PROVIDER": os.getenv("DEFAULT_LLM_PROVIDER", "anthropic"),
        "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),
        "ANTHROPIC_MODEL": os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OPENAI_MODEL": os.getenv("OPENAI_MODEL", "gpt-4"),
        "UPSTASH_REDIS_REST_URL": os.getenv("UPSTASH_REDIS_REST_URL", ""),
        "UPSTASH_REDIS_REST_TOKEN": os.getenv("UPSTASH_REDIS_REST_TOKEN", ""),
        "REDIS_URL": os.getenv("REDIS_URL", ""),
        "CACHE_TTL": os.getenv("CACHE_TTL", "3600"),
        "CACHE_SIMILARITY_THRESHOLD": os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95"),
        "VERBOSE": os.getenv("VERBOSE", "false").lower() == "true",
        "DEBUG": os.getenv("DEBUG", "false").lower() == "true",
    }

    return config


def verify_setup(verbose: bool = True) -> Tuple[bool, list]:
    """
    Verify that the workshop environment is properly configured.

    This checks:
    - Python version (3.10+)
    - Required packages installed
    - At least one LLM API key configured
    - Redis connection (for exercises 2 & 3)

    Args:
        verbose: If True, print detailed status messages

    Returns:
        Tuple[bool, list]: (all_checks_passed, list_of_issues)

    Examples:
        >>> success, issues = verify_setup()
        >>> if not success:
        ...     print("Setup issues:", issues)
    """
    issues = []

    # Check Python version
    if verbose:
        print("Verifying setup...\n")
        print(f"Python version: {sys.version}")

    if sys.version_info < (3, 10):
        issues.append("Python 3.10+ required")
        if verbose:
            print("❌ Python version too old (need 3.10+)")
    else:
        if verbose:
            print("✅ Python version OK")

    # Check required packages
    required_packages = [
        "langgraph",
        "langchain",
        "langchain_anthropic",
        "langchain_openai",
        "redis",
        "dotenv"
    ]

    for package in required_packages:
        try:
            __import__(package)
            if verbose:
                print(f"✅ {package} installed")
        except ImportError:
            issues.append(f"Missing package: {package}")
            if verbose:
                print(f"❌ {package} not installed")

    # Check LLM API keys
    config = load_config()
    anthropic_key = config.get("ANTHROPIC_API_KEY")
    openai_key = config.get("OPENAI_API_KEY")

    if not anthropic_key and not openai_key:
        issues.append("No LLM API key configured (need ANTHROPIC_API_KEY or OPENAI_API_KEY)")
        if verbose:
            print("❌ No LLM API key found")
    else:
        provider = config.get("DEFAULT_LLM_PROVIDER", "anthropic")
        if provider == "anthropic" and anthropic_key:
            if verbose:
                print(f"✅ Anthropic API key configured (starts with: {anthropic_key[:10]}...)")
        elif provider == "openai" and openai_key:
            if verbose:
                print(f"✅ OpenAI API key configured (starts with: {openai_key[:10]}...)")
        else:
            if anthropic_key:
                if verbose:
                    print(f"✅ Anthropic API key configured")
            if openai_key:
                if verbose:
                    print(f"✅ OpenAI API key configured")

    # Check Redis configuration
    redis_url = config.get("UPSTASH_REDIS_REST_URL") or config.get("REDIS_URL")
    if redis_url:
        if verbose:
            print("✅ Redis URL configured")

        # Try to connect
        try:
            from redis import Redis
            redis_token = config.get("UPSTASH_REDIS_REST_TOKEN")
            if redis_token:
                # Upstash Redis
                redis_client = Redis.from_url(
                    redis_url,
                    password=redis_token,
                    decode_responses=True
                )
            else:
                # Standard Redis
                redis_client = Redis.from_url(redis_url, decode_responses=True)

            # Test connection
            redis_client.ping()
            if verbose:
                print("✅ Redis connection successful")
        except Exception as e:
            issues.append(f"Redis connection failed: {str(e)}")
            if verbose:
                print(f"❌ Redis connection failed: {e}")
    else:
        if verbose:
            print("⚠️  Redis not configured (required for exercises 2 & 3)")

    # Summary
    if verbose:
        print("\n" + "="*50)
        if not issues:
            print("✅ Setup complete! Ready for workshop.")
        else:
            print("❌ Setup incomplete. Issues found:")
            for issue in issues:
                print(f"   - {issue}")
        print("="*50)

    return (len(issues) == 0, issues)


def get_redis_client():
    """
    Get a configured Redis client.

    Returns:
        Redis: Redis client instance

    Raises:
        ValueError: If Redis is not configured
        ConnectionError: If cannot connect to Redis

    Examples:
        >>> redis_client = get_redis_client()
        >>> redis_client.set("test_key", "test_value")
    """
    config = load_config()

    redis_url = config.get("UPSTASH_REDIS_REST_URL") or config.get("REDIS_URL")
    if not redis_url:
        raise ValueError(
            "Redis not configured. Set UPSTASH_REDIS_REST_URL or REDIS_URL in .env"
        )

    try:
        from redis import Redis

        redis_token = config.get("UPSTASH_REDIS_REST_TOKEN")
        if redis_token:
            # Upstash Redis with token
            redis_client = Redis.from_url(
                redis_url,
                password=redis_token,
                decode_responses=True
            )
        else:
            # Standard Redis
            redis_client = Redis.from_url(redis_url, decode_responses=True)

        # Test connection
        redis_client.ping()
        return redis_client

    except Exception as e:
        raise ConnectionError(f"Failed to connect to Redis: {e}")


def print_workshop_config():
    """
    Print current workshop configuration in a readable format.

    Useful for debugging and confirming setup.
    """
    config = load_config()

    print("\n" + "="*60)
    print("WORKSHOP CONFIGURATION")
    print("="*60)

    print("\n📱 LLM Provider:")
    print(f"   Default: {config['DEFAULT_LLM_PROVIDER']}")

    if config['ANTHROPIC_API_KEY']:
        print(f"   Anthropic: ✅ Configured")
        print(f"   Model: {config['ANTHROPIC_MODEL']}")
    else:
        print(f"   Anthropic: ❌ Not configured")

    if config['OPENAI_API_KEY']:
        print(f"   OpenAI: ✅ Configured")
        print(f"   Model: {config['OPENAI_MODEL']}")
    else:
        print(f"   OpenAI: ❌ Not configured")

    print("\n💾 Redis Cache:")
    if config['UPSTASH_REDIS_REST_URL']:
        print(f"   URL: {config['UPSTASH_REDIS_REST_URL']}")
        print(f"   Token: {'*' * 20}")
        print(f"   TTL: {config['CACHE_TTL']} seconds")
        print(f"   Similarity: {config['CACHE_SIMILARITY_THRESHOLD']}")
    elif config['REDIS_URL']:
        print(f"   URL: {config['REDIS_URL']}")
    else:
        print(f"   ❌ Not configured")

    print("\n🔧 Settings:")
    print(f"   Verbose: {config['VERBOSE']}")
    print(f"   Debug: {config['DEBUG']}")

    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    # Run verification when executed directly
    print_workshop_config()
    verify_setup(verbose=True)
