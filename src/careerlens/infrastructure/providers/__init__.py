"""Vendor adapters.

Each module here translates between `LLMRequest`/`LLMResponse` and one vendor's
wire format, and nothing else. Cross-cutting concerns (retry, cache, metrics,
budget) live in `llm/routing.py` so they are implemented once.
"""

from careerlens.config import Settings
from careerlens.exceptions import MissingCredentialError
from careerlens.infrastructure.providers.fake_provider import FakeProvider
from careerlens.llm.client import Provider

__all__ = ["FakeProvider", "build_providers"]


def build_providers(settings: Settings) -> dict[str, Provider]:
    """Construct the adapters the configuration actually needs.

    Only the providers referenced by a configured role are built, so a
    deployment that uses OpenAI never needs the Gemini extra installed, and a
    missing key surfaces at start-up rather than on the first user request.
    """
    required = {settings.model_for_role(role).provider for role in settings.llm.roles}
    # The fake provider is always available: it costs nothing and it is what
    # `make demo` and the offline evaluations run against.
    providers: dict[str, Provider] = {"fake": FakeProvider()}

    for name in sorted(required):
        if name == "fake":
            continue
        key = settings.api_key_for(name)
        if not key:
            env_var = "OPENAI_API_KEY" if name == "openai" else "GOOGLE_API_KEY"
            raise MissingCredentialError(
                f"No API key configured for the {name} provider",
                provider=name,
                env_var=env_var,
                hint=(
                    f"Set {env_var} in .env, or set "
                    "CAREERLENS_LLM__PROVIDER=fake to run without credentials."
                ),
            )
        if name == "openai":
            from careerlens.infrastructure.providers.openai_provider import (
                OpenAIProvider,
            )

            providers[name] = OpenAIProvider(
                api_key=key, base_url=settings.openai_base_url
            )
        elif name == "gemini":
            from careerlens.infrastructure.providers.gemini_provider import (
                GeminiProvider,
            )

            providers[name] = GeminiProvider(api_key=key)

    return providers
