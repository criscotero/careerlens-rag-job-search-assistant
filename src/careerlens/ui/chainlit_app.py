"""Chainlit demo UI.

    uv run --extra ui chainlit run src/careerlens/ui/chainlit_app.py

This is a thin shell over `AnswerTurn` -- the same use case the API calls. It
contains no orchestration, no prompts, and no retrieval logic, which is why the
two surfaces cannot drift apart in behaviour.

The API is the primary interface. This exists because a job-search assistant is
easier to evaluate by talking to it than by reading JSON, and because the
citation panel makes the grounding guarantee visible: every posting shown is one
that was actually retrieved.
"""

from __future__ import annotations

import asyncio
import io
import secrets
from pathlib import Path
from typing import Any

import chainlit as cl

from careerlens.api.dependencies import AppContainer
from careerlens.config import get_settings
from careerlens.exceptions import CareerLensError, DocumentParseError
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import configure_logging, get_logger, request_context
from careerlens.security.validation import extract_text_from_pdf

log = get_logger(__name__)

_UPLOAD_TIMEOUT_S = 180
_container: AppContainer | None = None


def _get_container() -> AppContainer:
    """Build the object graph once, on first use."""
    global _container  # noqa: PLW0603 - chainlit has no app context
    if _container is None:
        settings = get_settings()
        configure_logging(
            level=settings.observability.log_level,
            fmt=settings.observability.log_format,
        )
        _container = AppContainer.build(settings)
    return _container


@cl.on_chat_start
async def start() -> None:
    """Greet, check readiness, and optionally take a resume."""
    try:
        container = await asyncio.to_thread(_get_container)
    except CareerLensError as exc:
        await cl.Message(
            content=(
                f"**Cannot start.** {exc.message}\n\n"
                "Check your `.env`, or run with "
                "`CAREERLENS_LLM__PROVIDER=fake` to explore without credentials."
            )
        ).send()
        return

    cl.user_session.set("session_id", secrets.token_urlsafe(12).replace("-", "_"))

    if not container.index_ready or container.index is None:
        await cl.Message(
            content=(
                "**The job index is not built**, so I cannot search for roles.\n\n"
                "Build it with `make index`, then restart."
            )
        ).send()
        return

    settings = container.settings
    await cl.Message(
        content=(
            "### CareerLens\n\n"
            f"Searching **{container.index.size:,} chunks** from an indexed job "
            "corpus. Every posting I mention is one the search actually "
            "returned -- answers citing anything else are blocked before you "
            "see them.\n\n"
            "Ask me about roles, or upload a resume first for better matching.\n\n"
            f"_Model: `{settings.model_for_role('answer').model}` "
            f"· retrieval: hybrid dense + BM25 · "
            f"budget: ${settings.llm.request_cost_budget_usd:.2f}/request_"
        )
    ).send()

    await _maybe_collect_resume(container)


async def _maybe_collect_resume(container: AppContainer) -> None:
    """Offer a resume upload. Declining is fine -- search works without one."""
    files = await cl.AskFileMessage(
        content=(
            "Upload a resume PDF for personalised matching, or skip and just "
            "ask me about roles."
        ),
        accept=["application/pdf"],
        max_size_mb=max(1, container.settings.api.max_upload_bytes // 1_048_576),
        timeout=_UPLOAD_TIMEOUT_S,
        raise_on_timeout=False,
    ).send()

    if not files:
        await cl.Message(
            content="No resume uploaded. Ask me about roles whenever you like."
        ).send()
        return

    status = cl.Message(content="Reading your resume...")
    await status.send()

    try:
        payload = await asyncio.to_thread(Path(files[0].path).read_bytes)

        text = await asyncio.to_thread(extract_text_from_pdf, io.BytesIO(payload))

        assert container.profiles is not None
        profile = await container.profiles.extract(
            text,
            budget=RequestBudget(
                max_tokens=container.settings.llm.request_token_budget,
                max_cost_usd=container.settings.llm.request_cost_budget_usd,
            ),
        )
    except DocumentParseError as exc:
        status.content = (
            f"**That PDF could not be read.** {exc.message}\n\n"
            "Scanned or image-only documents are not supported. You can still "
            "search without a resume."
        )
        await status.update()
        return
    except CareerLensError as exc:
        log.warning("ui.profile_failed", error_code=exc.error_code)
        status.content = (
            "I could not extract a profile from that resume. You can still "
            "search without one."
        )
        await status.update()
        return

    years = (
        f"{profile.years_experience:g} years"
        if profile.years_experience
        else "not stated"
    )
    session_id = str(cl.user_session.get("session_id"))
    container.sessions.get_or_create(session_id).profile = profile
    cl.user_session.set("has_profile", True)

    # Show the extraction back. This is the only point at which a person can
    # catch a bad extraction before it degrades every subsequent search.
    status.content = (
        "**Profile extracted** -- correct me if any of this is wrong:\n\n"
        f"- **Summary:** {profile.headline or '(none)'}\n"
        f"- **Seniority:** {profile.seniority}\n"
        f"- **Experience:** {years}\n"
        f"- **Skills:** {', '.join(profile.skills[:15]) or '(none found)'}\n\n"
        "What kind of role are you looking for?"
    )
    await status.update()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Serve one turn through the same use case the API uses."""
    container = _get_container()
    if not container.index_ready or container.answer_turn is None:
        await cl.Message(content="The job index is not available.").send()
        return

    session_id = str(cl.user_session.get("session_id") or "anonymous")
    request_id = secrets.token_hex(8)

    thinking = cl.Message(content="")
    await thinking.send()

    try:
        with request_context(request_id=request_id, surface="chainlit"):
            result = await container.answer_turn.execute(
                message=message.content,
                session_id=session_id,
                request_id=request_id,
            )
    except CareerLensError as exc:
        thinking.content = f"**{exc.message}**"
        await thinking.update()
        return
    except Exception:
        log.exception("ui.turn_failed")
        thinking.content = (
            "Something went wrong answering that. Please try again.\n\n"
            f"_Request id: `{request_id}`_"
        )
        await thinking.update()
        return

    thinking.content = result.answer
    await thinking.update()

    elements = _citation_elements(result)
    if elements:
        await cl.Message(content="**Postings referenced**", elements=elements).send()

    await cl.Message(content=_footer(result)).send()


def _citation_elements(result: Any) -> list[cl.Text]:
    """Render each cited posting as an inspectable panel."""
    by_id = {rec["job_id"]: rec for rec in result.recommendations}
    elements: list[cl.Text] = []

    for citation in result.citations:
        recommendation = by_id.get(citation.job_id, {})
        lines = [f"**{citation.title}** — {citation.company}"]
        if citation.url:
            lines.append(f"[Apply]({citation.url})")
        if recommendation.get("why_it_fits"):
            lines.append(f"\n**Why it fits:** {recommendation['why_it_fits']}")
        if recommendation.get("concerns"):
            lines.append(f"\n**Gaps:** {recommendation['concerns']}")
        lines.append(f"\n_`{citation.job_id}`_")

        elements.append(
            cl.Text(
                name=f"{citation.rank}. {citation.title[:44]}",
                content="\n".join(lines),
                display="inline",
            )
        )
    return elements


def _footer(result: Any) -> str:
    """Surface the numbers a user would otherwise never see.

    Showing cost, latency and the guardrail verdict on every turn is a
    deliberate choice: it makes the system's economics and its failure modes
    legible instead of hidden.
    """
    parts = [
        f"`{result.strategy}`",
        f"{result.latency_ms:.0f} ms",
        f"${result.cost_usd:.5f}",
        f"{result.model_calls} model call{'s' if result.model_calls != 1 else ''}",
    ]
    if not result.grounded:
        parts.append("**answer withheld: ungrounded citations**")
    elif result.degraded:
        parts.append(f"**degraded: {result.degraded_reason}**")

    footer = "_" + " · ".join(parts) + "_"
    if result.followup_question:
        footer = f"{result.followup_question}\n\n{footer}"
    return footer
