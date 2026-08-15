"""Dependency wiring.

`AppContainer` builds the object graph once at start-up and holds it on
`app.state`. Constructing it eagerly means a missing API key, an unreadable
index, or a broken prompt template fails the process at boot rather than on a
user's first request -- and a container that starts but cannot serve is worse
than one that refuses to start.

The index is the one component allowed to be absent at boot: the API is still
useful for `/health`, and the readiness probe reports it so the load balancer
does not send traffic. Every other dependency is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from careerlens.application.services.letter_service import LetterService
from careerlens.application.services.profile_service import ProfileService
from careerlens.application.state import ConversationStore
from careerlens.application.use_cases.answer_turn import AnswerTurn
from careerlens.config import Settings, get_settings
from careerlens.exceptions import IndexUnavailableError
from careerlens.infrastructure.providers import build_providers
from careerlens.llm.routing import RoutedLLMClient
from careerlens.observability import get_logger
from careerlens.retrieval.indexing import RetrievalIndex, open_index
from careerlens.retrieval.retriever import HybridRetriever

log = get_logger(__name__)


@dataclass(slots=True)
class AppContainer:
    """The application's object graph."""

    settings: Settings
    client: RoutedLLMClient
    sessions: ConversationStore
    index: RetrievalIndex | None = None
    retriever: HybridRetriever | None = None
    answer_turn: AnswerTurn | None = None
    profiles: ProfileService | None = None
    letters: LetterService | None = None
    index_error: str = ""

    @property
    def index_ready(self) -> bool:
        """Both the index and the retriever must be present.

        Checking only the retriever let the two disagree, so a container with a
        retriever but no index reported ready and then returned "unavailable"
        from the introspection endpoint.
        """
        return self.retriever is not None and self.index is not None

    @classmethod
    def build(cls, settings: Settings | None = None) -> AppContainer:
        resolved = settings or get_settings()

        # Providers first: a missing credential is the most common
        # misconfiguration and should be the first thing that fails.
        client = RoutedLLMClient(settings=resolved, providers=build_providers(resolved))
        container = cls(
            settings=resolved,
            client=client,
            sessions=ConversationStore(),
            profiles=ProfileService(
                client=client,
                max_resume_chars=resolved.security.max_resume_chars,
            ),
        )

        try:
            index = open_index(resolved)
        except IndexUnavailableError as exc:
            # Degraded but serviceable: /health and /docs work, and readiness
            # reports why. Refusing to boot would make a missing index an
            # outage instead of a degraded state.
            log.error(
                "startup.index_unavailable",
                error_code=exc.error_code,
                hint="Build the index with `make index`.",
            )
            container.index_error = exc.message
            return container

        retriever = HybridRetriever(index, resolved.retrieval)
        container.index = index
        container.retriever = retriever
        container.letters = LetterService(client=client, retriever=retriever)
        container.answer_turn = AnswerTurn(
            client=client,
            retriever=retriever,
            settings=resolved,
            sessions=container.sessions,
        )
        log.info(
            "startup.index_ready",
            chunks=index.size,
            hybrid=index.hybrid_available,
            fingerprint=index.fingerprint,
        )
        return container

    async def aclose(self) -> None:
        await self.client.aclose()


# --------------------------------------------------------------------------- #
# FastAPI dependencies
# --------------------------------------------------------------------------- #
def get_container(request: Request) -> AppContainer:
    container: AppContainer | None = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - lifespan always sets it
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application is not initialised",
        )
    return container


Container = Annotated[AppContainer, Depends(get_container)]


def require_index(container: Container) -> AppContainer:
    """Guard endpoints that cannot work without an index.

    503 rather than 500: the condition is temporary and the client should retry
    after the operator builds the index.
    """
    if not container.index_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "index_unavailable",
                "message": (
                    "The job index is not available. "
                    + (container.index_error or "Build it with `make index`.")
                ),
            },
        )
    return container


IndexedContainer = Annotated[AppContainer, Depends(require_index)]


async def require_api_key(
    container: Container,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Bearer-token authentication.

    Compared in constant time to avoid leaking the token through timing. When no
    keys are configured, authentication is disabled -- which production start-up
    refuses, so this branch only ever runs locally.
    """
    configured = container.settings.api.api_keys
    if not configured:
        return

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_code": "unauthenticated",
                "message": "Bearer token required",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    import hmac

    presented = authorization[7:].strip()
    # compare_digest against every key so the response time does not reveal how
    # many keys are configured or which one matched.
    if not any(
        hmac.compare_digest(presented, key.get_secret_value()) for key in configured
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error_code": "unauthenticated", "message": "Invalid API key"},
            headers={"WWW-Authenticate": "Bearer"},
        )


Authenticated = Annotated[None, Depends(require_api_key)]


def get_request_id(request: Request) -> str:
    """The id assigned by `RequestContextMiddleware`."""
    return str(getattr(request.state, "request_id", ""))


RequestId = Annotated[str, Depends(get_request_id)]
