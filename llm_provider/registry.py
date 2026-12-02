from llm_provider.providers import (
    anthropic_client,
    azure_client,
    cerebras_client,
    deepinfra_client,
    gemini_client,
    groq_client,
    openai_client,
    openrouter_client,
    vertex_client,
)

PROVIDER_REGISTRY = {
    "openai": openai_client.build_client,
    "anthropic": anthropic_client.build_client,
    "azure": azure_client.build_client,
    "groq": groq_client.build_client,
    "gemini": gemini_client.build_client,
    "deepinfra": deepinfra_client.build_client,
    "cerebras": cerebras_client.build_client,
    "openrouter": openrouter_client.build_client,
    "vertex": vertex_client.build_client,
}


def get_builder(provider_name: str):
    builder = PROVIDER_REGISTRY.get(provider_name)
    if builder is None:
        supported = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(f"Unsupported provider '{provider_name}'. Supported: {supported}")
    return builder


def register_provider(provider_name: str, builder) -> None:
    PROVIDER_REGISTRY[provider_name] = builder
