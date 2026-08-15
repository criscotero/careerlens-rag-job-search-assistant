"""Configuration from the environment.

Every value here is one a deployment sets, and the list fields in particular had
a defect that made the *documented* configuration crash on start-up:
pydantic-settings JSON-decodes complex fields from the environment before any
validator runs, so the comma-separated form used by `.env.example` and
`docker-compose.yml` raised `error parsing value for field "api"`.

The container would not boot. Nothing caught it because every test built
`Settings` in Python rather than through the environment.
"""

from __future__ import annotations

import pytest

from careerlens.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_cache():  # type: ignore[no-untyped-def]
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


pytestmark = pytest.mark.unit


class TestListFieldsFromEnvironment:
    """The exact forms `.env.example` and docker-compose.yml document."""

    def test_single_cors_origin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_API__CORS_ORIGINS", "http://localhost:8000")
        assert get_settings().api.cors_origins == ["http://localhost:8000"]

    def test_multiple_cors_origins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            "CAREERLENS_API__CORS_ORIGINS", "http://a.test,http://b.test"
        )
        assert get_settings().api.cors_origins == ["http://a.test", "http://b.test"]

    def test_empty_string_means_empty_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`${VAR:-}` in a shell or compose file expands to an empty string.

        Treating that as a parse error makes "leave it unset" a crash.
        """
        monkeypatch.setenv("CAREERLENS_API__API_KEYS", "")
        assert get_settings().api.api_keys == []

    def test_multiple_api_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_API__API_KEYS", "key-one,key-two")
        keys = get_settings().api.api_keys
        assert [k.get_secret_value() for k in keys] == ["key-one", "key-two"]

    def test_whitespace_is_trimmed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_API__API_KEYS", " a , b ,, c ")
        keys = get_settings().api.api_keys
        assert [k.get_secret_value() for k in keys] == ["a", "b", "c"]

    def test_the_full_docker_compose_environment_boots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exactly what `docker-compose.yml` sets. This combination crashed."""
        for key, value in {
            "CAREERLENS_ENVIRONMENT": "local",
            "CAREERLENS_INDEX_DIR": "/data/chroma",
            "CAREERLENS_OBSERVABILITY__LOG_FORMAT": "json",
            "CAREERLENS_API__CORS_ORIGINS": "http://localhost:8000",
            "CAREERLENS_LLM__PROVIDER": "fake",
            "OPENAI_API_KEY": "",
            "CAREERLENS_API__API_KEYS": "",
        }.items():
            monkeypatch.setenv(key, value)

        settings = get_settings()
        assert settings.llm.provider == "fake"
        assert settings.api.api_keys == []
        assert settings.api.cors_origins == ["http://localhost:8000"]
        assert settings.observability.log_format == "json"

    def test_yaml_list_form_still_works(self) -> None:
        """The environment override must not break the committed YAML."""
        assert isinstance(get_settings().api.cors_origins, list)


class TestScalarOverrides:
    def test_nested_int(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_RETRIEVAL__TOP_K_JOBS", "9")
        assert get_settings().retrieval.top_k_jobs == 9

    def test_nested_float(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_LLM__REQUEST_TIMEOUT_S", "12.5")
        assert get_settings().llm.request_timeout_s == 12.5

    def test_nested_bool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAREERLENS_RETRIEVAL__RERANK_ENABLED", "true")
        assert get_settings().retrieval.rerank_enabled is True

    def test_environment_beats_yaml(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The documented precedence. It was inverted once already."""
        baseline = get_settings().retrieval.top_k_jobs
        get_settings.cache_clear()
        monkeypatch.setenv("CAREERLENS_RETRIEVAL__TOP_K_JOBS", str(baseline + 5))
        assert get_settings().retrieval.top_k_jobs == baseline + 5

    def test_unset_sections_keep_their_yaml_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Overriding one nested field must not wipe its siblings."""
        monkeypatch.setenv("CAREERLENS_RETRIEVAL__TOP_K_JOBS", "9")
        retrieval = get_settings().retrieval
        assert retrieval.top_k_jobs == 9
        assert retrieval.embedding_model == "all-MiniLM-L6-v2"
        assert retrieval.hybrid_enabled is True


class TestProductionInvariants:
    """Configurations that are merely unwise locally are fatal in production."""

    @pytest.mark.parametrize(
        ("field", "value", "fragment"),
        [
            ("api_keys", [], "unauthenticated"),
            ("cors_origins", ["*"], "cors_origins"),
        ],
    )
    def test_unsafe_api_settings_refuse_to_boot(
        self, field: str, value: object, fragment: str
    ) -> None:
        base = get_settings().model_copy(deep=True)
        payload = base.model_dump()
        payload["environment"] = "production"
        payload["api"][field] = value
        payload["api"].setdefault("api_keys", ["k"])
        if field == "cors_origins":
            payload["api"]["api_keys"] = ["k"]

        with pytest.raises(ValueError, match=fragment):
            Settings.model_validate(payload)

    def test_prompt_logging_refuses_to_boot_in_production(self) -> None:
        """Prompts contain resume text."""
        payload = get_settings().model_copy(deep=True).model_dump()
        payload["environment"] = "production"
        payload["api"]["api_keys"] = ["k"]
        payload["observability"]["log_prompts"] = True
        payload["observability"]["log_format"] = "json"

        with pytest.raises(ValueError, match="log_prompts"):
            Settings.model_validate(payload)

    def test_fake_provider_refuses_to_boot_in_production(self) -> None:
        payload = get_settings().model_copy(deep=True).model_dump()
        payload["environment"] = "production"
        payload["api"]["api_keys"] = ["k"]
        payload["observability"]["log_format"] = "json"
        payload["llm"]["provider"] = "fake"

        with pytest.raises(ValueError, match="fake"):
            Settings.model_validate(payload)
