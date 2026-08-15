"""Provider construction and credential handling.

The most common way this system fails to start is a missing or misconfigured
credential. That path should fail at boot with an actionable message, not on a
user's first request with a stack trace.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from careerlens.exceptions import ConfigurationError, MissingCredentialError
from careerlens.infrastructure.providers import FakeProvider, build_providers

pytestmark = pytest.mark.unit


class TestProviderConstruction:
    def test_fake_provider_needs_no_credential(self, settings) -> None:  # type: ignore[no-untyped-def]
        """The escape hatch the test suite, `make demo`, and CI all rely on."""
        providers = build_providers(settings)
        assert isinstance(providers["fake"], FakeProvider)

    def test_fake_is_always_available(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Even when the configured provider is a real one, so a deployment can
        fall back to it without reinstalling anything."""
        changed = settings.model_copy(deep=True)
        changed.llm.roles = dict.fromkeys(changed.llm.roles, "gpt-4o-mini")
        changed.openai_api_key = SecretStr("sk-test-key")
        assert "fake" in build_providers(changed)

    def test_missing_credential_fails_with_a_remedy(self, settings) -> None:  # type: ignore[no-untyped-def]
        changed = settings.model_copy(deep=True)
        changed.llm.roles = dict.fromkeys(changed.llm.roles, "gpt-4o-mini")
        changed.openai_api_key = None

        with pytest.raises(MissingCredentialError) as excinfo:
            build_providers(changed)

        detail = str(excinfo.value)
        assert "OPENAI_API_KEY" in detail
        assert "fake" in detail, "the message must name the credential-free option"

    def test_only_required_providers_are_built(self, settings) -> None:  # type: ignore[no-untyped-def]
        """A deployment using OpenAI must not need the Gemini extra installed."""
        changed = settings.model_copy(deep=True)
        changed.llm.roles = dict.fromkeys(changed.llm.roles, "gpt-4o-mini")
        changed.openai_api_key = SecretStr("sk-test-key")

        providers = build_providers(changed)
        assert "gemini" not in providers


class TestRoleResolution:
    def test_role_resolves_to_a_registered_model(self, settings) -> None:  # type: ignore[no-untyped-def]
        assert settings.model_for_role("answer").provider == "fake"

    def test_unknown_role_is_a_configuration_error(self, settings) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ConfigurationError) as excinfo:
            settings.model_for_role("nonexistent")
        assert "known_roles" in str(excinfo.value)

    def test_provider_override_remaps_every_role(self, settings) -> None:  # type: ignore[no-untyped-def]
        """`CAREERLENS_LLM__PROVIDER=fake` has to actually switch providers.

        Routing is per-role, so without the override validator this setting
        would be inert -- which it silently was, until the offline evaluation
        turned out to be measuring the wrong thing.
        """
        assert settings.llm.provider == "fake"
        assert {settings.models[a].provider for a in settings.llm.roles.values()} == {
            "fake"
        }

    def test_api_key_lookup_by_provider(self, settings) -> None:  # type: ignore[no-untyped-def]
        changed = settings.model_copy(deep=True)
        changed.openai_api_key = SecretStr("sk-abc")
        assert changed.api_key_for("openai") == "sk-abc"
        assert changed.api_key_for("fake") is None
