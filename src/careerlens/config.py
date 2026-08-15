"""Configuration.

Three layers, lowest precedence first:

1. Field defaults in this module (always valid, always runnable).
2. YAML files under ``configs/`` -- the tunables a reviewer wants to read and
   diff: chunk sizes, top-k, model names, budgets, thresholds.
3. Environment variables / ``.env`` -- deployment specifics and every secret.

Secrets are *only* ever read from the environment; nothing secret belongs in a
YAML file that is committed to the repository.

Environment variables use the ``CAREERLENS_`` prefix and ``__`` to descend into
nested sections, e.g. ``CAREERLENS_RETRIEVAL__TOP_K_JOBS=8``. Provider API keys
keep their conventional unprefixed names (``OPENAI_API_KEY``) so that standard
tooling and container secrets work without translation.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from careerlens.exceptions import ConfigurationError

# The repository root: src/careerlens/config.py -> src/careerlens -> src -> root
ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"

Environment = Literal["local", "ci", "production"]
ProviderName = Literal["openai", "gemini", "fake"]


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
class ModelSpec(BaseModel):
    """One entry in the model registry (``configs/models.yaml``).

    Prices are USD per million tokens and are recorded here rather than looked
    up at runtime so that cost accounting is reproducible and testable. They are
    provider list prices at the time of writing and will drift; see
    ``docs/cost.md`` for how to refresh them.
    """

    model_config = {"frozen": True}

    provider: ProviderName
    model: str
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    input_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)
    supports_structured_output: bool = True
    supports_tools: bool = True
    notes: str = ""


class LLMSettings(BaseModel):
    """Provider selection, budgets, and reliability policy."""

    provider: ProviderName = "openai"

    #: Logical roles -> keys in the model registry. Routing is by role, never by
    #: hard-coded model name at a call site. See llm/routing.py.
    roles: dict[str, str] = Field(
        default_factory=lambda: {
            "extract": "gpt-4o-mini",
            "answer": "gpt-4o-mini",
            "draft": "gpt-4o-mini",
            "judge": "gpt-4o",
        }
    )

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    #: Hard ceiling applied on top of whatever a prompt asks for.
    max_output_tokens: int = Field(default=1024, gt=0)
    request_timeout_s: float = Field(default=30.0, gt=0)
    #: Total attempts, not extra retries. 1 disables retrying.
    max_attempts: int = Field(default=3, ge=1, le=6)
    backoff_base_s: float = Field(default=0.5, gt=0)
    backoff_max_s: float = Field(default=8.0, gt=0)
    #: Per-request ceiling across every model call made while serving it.
    request_token_budget: int = Field(default=60_000, gt=0)
    request_cost_budget_usd: float = Field(default=0.10, gt=0)
    #: Cache deterministic (temperature == 0) completions in-process.
    cache_enabled: bool = True
    cache_max_entries: int = Field(default=512, ge=0)
    #: Bound on concurrent in-flight provider calls, protecting rate limits.
    max_concurrency: int = Field(default=8, ge=1)


class ChunkingSettings(BaseModel):
    """How a job posting becomes retrievable units."""

    #: Target chunk size in characters. Chosen so a chunk holds roughly one
    #: section of a posting (requirements, responsibilities, benefits) rather
    #: than a sentence fragment. See docs/decisions/0003.
    chunk_size: int = Field(default=1200, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    #: Postings shorter than this are indexed whole rather than split.
    min_chunk_chars: int = Field(default=200, ge=0)
    #: Drop postings whose cleaned description is shorter than this: they are
    #: almost always scraping artefacts ("Apply on our website").
    min_document_chars: int = Field(default=280, ge=0)

    @model_validator(mode="after")
    def _overlap_fits(self) -> ChunkingSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class RetrievalSettings(BaseModel):
    """Hybrid retrieval configuration (``configs/retrieval.yaml``)."""

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_backend: Literal["onnx", "sentence-transformers"] = "onnx"
    embedding_dim: int = Field(default=384, gt=0)
    embedding_batch_size: int = Field(default=64, gt=0)

    collection: str = "job_postings"
    distance: Literal["cosine", "l2", "ip"] = "cosine"

    #: Chunks pulled from each retriever before fusion. Deliberately wider than
    #: the final k so that fusion and consolidation have material to work with.
    dense_candidates: int = Field(default=60, gt=0)
    lexical_candidates: int = Field(default=60, gt=0)
    #: Reciprocal-rank-fusion damping constant. 60 is the value from the
    #: original RRF paper and we have not tuned it.
    rrf_k: int = Field(default=60, gt=0)
    hybrid_enabled: bool = True

    #: Final number of *postings* (not chunks) handed to the generator.
    top_k_jobs: int = Field(default=6, gt=0)
    #: Chunks kept per posting when building context.
    max_chunks_per_job: int = Field(default=2, gt=0)
    #: Below this fused score a posting is treated as noise and dropped.
    min_relevance_score: float = Field(default=0.0, ge=0.0)

    #: Relevance floors, expressed as *dense cosine similarity* rather than
    #: fused score. Fused RRF scores are rank-derived and carry no absolute
    #: meaning -- 0.03 is neither good nor bad -- whereas cosine similarity is
    #: comparable across queries and can therefore be thresholded.
    #:
    #: `min_query_similarity`: if the single best chunk in the whole corpus does
    #: not reach this, the corpus has nothing for this query and retrieval
    #: returns empty rather than the ten least-bad postings.
    #: `min_job_similarity`: drops the long tail within an answerable query.
    #:
    #: Calibrated against measured distributions on this corpus; see
    #: docs/evaluation.md for the data and the margin.
    min_query_similarity: float = Field(default=0.50, ge=0.0, le=1.0)
    min_job_similarity: float = Field(default=0.42, ge=0.0, le=1.0)

    #: Maximal-marginal-relevance tradeoff: 1.0 = pure relevance, 0.0 = pure
    #: diversity. Applied across postings to avoid six near-identical listings.
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    rerank_enabled: bool = True
    #: Postings entering MMR. Reranking embeds each candidate, so this is the
    #: dominant term in query latency: at ~35 embeddings/s, reranking all ~60
    #: fused candidates costs ~1.5 s while the top 20 costs ~0.5 s. Candidates
    #: below rank 20 essentially never survive MMR into a top-6, so the wider
    #: pool buys latency and nothing else.
    rerank_candidates: int = Field(default=20, gt=0)

    #: Character budget for the retrieved-context block in the answer prompt.
    context_char_budget: int = Field(default=9_000, gt=0)


class AgentSettings(BaseModel):
    """Hard limits on the tool-calling loop. Every one of these is enforced."""

    enabled: bool = True
    max_iterations: int = Field(default=4, ge=1, le=10)
    max_wall_clock_s: float = Field(default=45.0, gt=0)
    max_tool_calls: int = Field(default=6, ge=1)
    #: Tools the loop may invoke. Anything else the model names is refused.
    allowed_tools: list[str] = Field(
        default_factory=lambda: ["search_jobs", "draft_cover_letter"]
    )


class APISettings(BaseModel):
    host: str = "0.0.0.0"  # noqa: S104 - containers must bind all interfaces
    port: int = Field(default=8000, gt=0, le=65535)
    root_path: str = ""

    # `NoDecode` on both: pydantic-settings JSON-decodes complex fields from the
    # environment *before* any validator runs, so a comma-separated value --
    # the format `.env.example` and `docker-compose.yml` both document --
    # crashed start-up with `error parsing value for field "api"`. NoDecode
    # hands the raw string to `_split_csv` instead.
    #
    #: Bearer tokens accepted by the API. Empty list disables auth, which is
    #: refused outright in production (see Settings._production_invariants).
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    rate_limit_per_minute: int = Field(default=30, ge=0)
    rate_limit_burst: int = Field(default=10, ge=1)

    max_request_bytes: int = Field(default=1_048_576, gt=0)
    max_upload_bytes: int = Field(default=10_485_760, gt=0)
    request_timeout_s: float = Field(default=90.0, gt=0)
    graceful_shutdown_s: float = Field(default=10.0, gt=0)

    @field_validator("api_keys", "cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        """Accept ``a,b,c`` from the environment as well as a YAML list.

        An empty string means an empty list, which is what `${VAR:-}` expands
        to in a shell or compose file. Treating that as a parse error would
        make "leave it unset" a start-up crash.
        """
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


class ObservabilitySettings(BaseModel):
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    #: Log full prompts and completions. Off by default: prompts carry resume
    #: text. Turning this on is a deliberate, auditable decision.
    log_prompts: bool = False
    metrics_enabled: bool = True
    #: Serve Prometheus metrics at /metrics.
    metrics_endpoint_enabled: bool = True
    service_name: str = "careerlens"


class SecuritySettings(BaseModel):
    #: Max characters accepted from a resume after extraction. Anything longer
    #: is truncated, bounding both cost and injection surface.
    max_resume_chars: int = Field(default=20_000, gt=0)
    max_query_chars: int = Field(default=2_000, gt=0)
    #: Strip suspected instruction-injection spans out of retrieved documents.
    sanitize_retrieved_documents: bool = True
    #: Redact emails / phone numbers / URLs before anything is logged.
    redact_pii_in_logs: bool = True
    #: Refuse to answer when the generator cites postings that were not
    #: retrieved. The alternative (warn and pass through) is unsafe.
    enforce_citation_grounding: bool = True


class EvaluationSettings(BaseModel):
    dataset_dir: Path = Path("evals/datasets")
    results_dir: Path = Path("evals/results")
    #: k values reported for Recall@k / Precision@k / nDCG@k.
    retrieval_k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    #: Regression gates enforced by `make eval-retrieval` and CI.
    min_recall_at_5: float = Field(default=0.0, ge=0.0, le=1.0)
    min_mrr: float = Field(default=0.0, ge=0.0, le=1.0)
    judge_role: str = "judge"


# --------------------------------------------------------------------------- #
# Root settings
# --------------------------------------------------------------------------- #
def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.is_file():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - config authoring error
        raise ConfigurationError(f"{path} is not valid YAML", detail=str(exc)) from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"{path} must contain a mapping at the top level")
    return loaded


class Settings(BaseSettings):
    """The single configuration object the application depends on."""

    model_config = SettingsConfigDict(
        env_prefix="CAREERLENS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Secrets are compared case-insensitively so OPENAI_API_KEY works.
        case_sensitive=False,
    )

    environment: Environment = "local"

    # Paths -----------------------------------------------------------------
    corpus_path: Path = Path("data/samples/jobs_sample.csv")
    index_dir: Path = Path("chroma")

    # Sections --------------------------------------------------------------
    llm: LLMSettings = Field(default_factory=LLMSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    api: APISettings = Field(default_factory=APISettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

    #: Model registry, keyed by the alias used in `llm.roles`.
    models: dict[str, ModelSpec] = Field(default_factory=dict)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Establish the precedence order: env > .env > YAML > defaults.

        The YAML layer has to be registered as a *source* rather than passed in
        as constructor keyword arguments. Init kwargs sit at the top of
        pydantic-settings' precedence chain, so passing YAML that way silently
        inverted the documented order and made every environment variable
        inert for any key the YAML files happened to set -- which was all of the
        interesting ones.
        """
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            _YamlSettingsSource(settings_cls),
        )

    # Secrets (unprefixed by convention) ------------------------------------
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")
    google_api_key: SecretStr | None = Field(default=None, alias="GOOGLE_API_KEY")

    # ----------------------------------------------------------------------
    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        """Make relative paths absolute against the repository root.

        Without this the CLI, the API and pytest would each resolve `chroma/`
        against a different working directory and silently use different
        indexes.
        """
        for field in ("corpus_path", "index_dir"):
            value = getattr(self, field)
            if not value.is_absolute():
                object.__setattr__(self, field, (ROOT_DIR / value).resolve())
        for field in ("dataset_dir", "results_dir"):
            value = getattr(self.evaluation, field)
            if not value.is_absolute():
                object.__setattr__(self.evaluation, field, (ROOT_DIR / value).resolve())
        return self

    @model_validator(mode="after")
    def _apply_provider_override(self) -> Settings:
        """Let `llm.provider` actually switch providers.

        Routing is per-role, so without this `llm.provider` would be inert: each
        role names a model, and each model names its own provider. That would
        make the documented `CAREERLENS_LLM__PROVIDER=fake` escape hatch --
        which the test suite, `make demo` and the offline evaluations rely on --
        silently do nothing.

        Setting `provider` remaps every role onto a registered model belonging
        to that provider, preferring one whose alias matches the provider name.
        """
        target = self.llm.provider
        current = {
            self.models[a].provider for a in self.llm.roles.values() if a in self.models
        }
        if not current or current == {target}:
            return self

        candidates = [a for a, spec in self.models.items() if spec.provider == target]
        if not candidates:
            raise ValueError(
                f"llm.provider is {target!r} but no model in the registry uses "
                f"that provider. Registered: {sorted(self.models)}"
            )
        preferred = target if target in candidates else sorted(candidates)[0]
        object.__setattr__(self.llm, "roles", dict.fromkeys(self.llm.roles, preferred))
        return self

    @model_validator(mode="after")
    def _roles_resolve(self) -> Settings:
        """Fail fast when a role points at a model that is not registered."""
        unknown = {
            role: alias
            for role, alias in self.llm.roles.items()
            if alias not in self.models
        }
        if unknown and self.models:
            raise ValueError(
                f"llm.roles reference unregistered models: {unknown}. "
                f"Known models: {sorted(self.models)}"
            )
        return self

    @model_validator(mode="after")
    def _production_invariants(self) -> Settings:
        """Configurations that are merely unwise locally are fatal in prod."""
        if self.environment != "production":
            return self
        problems: list[str] = []
        if not self.api.api_keys:
            problems.append("api.api_keys is empty (the API would be unauthenticated)")
        if "*" in self.api.cors_origins:
            problems.append("api.cors_origins contains '*'")
        if self.observability.log_prompts:
            problems.append("observability.log_prompts is on (resume text would leak)")
        if self.observability.log_format != "json":
            problems.append("observability.log_format should be 'json'")
        if self.llm.provider == "fake":
            problems.append("llm.provider is 'fake'")
        if problems:
            raise ValueError(
                "Refusing to start in production: " + "; ".join(sorted(problems))
            )
        return self

    # ----------------------------------------------------------------------
    def model_for_role(self, role: str) -> ModelSpec:
        """Resolve a logical role to a concrete model specification."""
        alias = self.llm.roles.get(role)
        if alias is None:
            raise ConfigurationError(
                "No model configured for role",
                role=role,
                known_roles=sorted(self.llm.roles),
            )
        spec = self.models.get(alias)
        if spec is None:
            raise ConfigurationError(
                "Role points at an unregistered model",
                role=role,
                alias=alias,
                known_models=sorted(self.models),
            )
        return spec

    def api_key_for(self, provider: ProviderName) -> str | None:
        secret = {
            "openai": self.openai_api_key,
            "gemini": self.google_api_key,
            "fake": None,
        }[provider]
        return secret.get_secret_value() if secret is not None else None

    @property
    def index_fingerprint(self) -> str:
        """Identity of an index built with the current settings.

        Stored on the collection at build time and checked at query time, so
        that changing the embedding model or chunking can never silently
        produce meaningless neighbours (see IndexMismatchError).
        """
        r, c = self.retrieval, self.chunking
        return (
            f"{r.embedding_model}|dim={r.embedding_dim}|dist={r.distance}"
            f"|chunk={c.chunk_size}/{c.chunk_overlap}|v2"
        )


#: YAML files are merged in this order; later files win on conflicts. Each file
#: is keyed by top-level `Settings` field names, so the split is purely about
#: what a reader wants to see side by side.
_CONFIG_FILES = ("app.yaml", "models.yaml", "retrieval.yaml", "evaluation.yaml")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `overlay` into `base`, returning a new mapping."""
    merged = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _settings_sources() -> dict[str, Any]:
    """Collapse the YAML layer into one mapping."""
    merged: dict[str, Any] = {}
    for filename in _CONFIG_FILES:
        merged = _deep_merge(merged, _load_yaml(filename))
    return merged


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Feeds `configs/*.yaml` into pydantic-settings at the lowest precedence.

    Nested sections are merged rather than replaced, so setting
    `CAREERLENS_RETRIEVAL__TOP_K_JOBS` overrides that one field and leaves the
    rest of the `retrieval` block from YAML intact. Whole-section replacement
    would mean any single environment override discarded every other value in
    its section.
    """

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._data = _settings_sources()

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        value = self._data.get(field_name)
        return value, field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object.

    Cached because building it reads files; call `get_settings.cache_clear()`
    in tests that need to re-read the environment.
    """
    try:
        # No kwargs: the YAML layer is registered as a settings *source* so that
        # environment variables take precedence over it. See
        # Settings.settings_customise_sources.
        return Settings()
    except ConfigurationError:
        raise
    except Exception as exc:  # pydantic ValidationError and friends
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc
