"""Loading, validating and rendering prompt templates.

Template syntax is deliberately `str.format`-style single braces with an
explicit declared variable list, not Jinja. Job postings and resumes routinely
contain `{`, `}` and `%` characters; a full template engine would try to
interpret them, and escaping user content on the way into a template engine is
exactly the class of bug that produces prompt injection. Here, substitution is a
single pass with no re-evaluation of the substituted text.
"""

from __future__ import annotations

import functools
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from careerlens.exceptions import ConfigurationError
from careerlens.llm.client import Message

TEMPLATE_DIR = Path(__file__).parent / "templates"

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_SECTION_RE = re.compile(r"^<<<(SYSTEM|USER|ASSISTANT)>>>\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """A prompt after substitution, ready to become an `LLMRequest`."""

    name: str
    version: str
    role: str
    messages: tuple[Message, ...]
    max_output_tokens: int | None = None
    temperature: float | None = None

    def char_count(self) -> int:
        return sum(len(m.content) for m in self.messages)


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """One versioned prompt."""

    name: str
    version: str
    #: Logical model role this prompt is written for ("extract", "answer", ...).
    role: str
    purpose: str
    #: Variables the template requires. Rendering with a different set fails.
    inputs: tuple[str, ...]
    sections: tuple[tuple[str, str], ...]
    max_output_tokens: int | None = None
    temperature: float | None = None
    notes: str = ""
    path: Path | None = field(default=None, compare=False)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_file(cls, path: Path) -> PromptTemplate:
        raw = path.read_text(encoding="utf-8")
        match = _FRONT_MATTER_RE.match(raw)
        if match is None:
            raise ConfigurationError(
                "Prompt file is missing its YAML front matter", path=str(path)
            )
        try:
            meta = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                "Prompt front matter is not valid YAML", path=str(path)
            ) from exc

        body = raw[match.end() :]
        sections = cls._split_sections(body, path)

        missing = {"name", "version", "role", "purpose"} - set(meta)
        if missing:
            raise ConfigurationError(
                "Prompt front matter is missing required keys",
                path=str(path),
                missing=sorted(missing),
            )

        template = cls(
            name=str(meta["name"]),
            version=str(meta["version"]),
            role=str(meta["role"]),
            purpose=str(meta["purpose"]),
            inputs=tuple(meta.get("inputs", ()) or ()),
            sections=sections,
            max_output_tokens=meta.get("max_output_tokens"),
            temperature=meta.get("temperature"),
            notes=str(meta.get("notes", "")),
            path=path,
        )
        template._check_declared_inputs()
        return template

    @staticmethod
    def _split_sections(body: str, path: Path) -> tuple[tuple[str, str], ...]:
        """Split `<<<SYSTEM>>>` / `<<<USER>>>` markers into ordered sections."""
        parts = _SECTION_RE.split(body)
        # split() yields [preamble, marker, text, marker, text, ...]
        if len(parts) < 3:
            raise ConfigurationError(
                "Prompt file declares no <<<SYSTEM>>> or <<<USER>>> section",
                path=str(path),
            )
        sections: list[tuple[str, str]] = []
        for index in range(1, len(parts) - 1, 2):
            marker = parts[index].strip().lower()
            content = parts[index + 1].strip()
            if content:
                sections.append((marker, content))
        if not sections:
            raise ConfigurationError(
                "Prompt file has only empty sections", path=str(path)
            )
        return tuple(sections)

    def _check_declared_inputs(self) -> None:
        """Fail at load time when the body and the front matter disagree."""
        used = self.referenced_variables()
        declared = set(self.inputs)
        if used - declared:
            raise ConfigurationError(
                "Prompt body references variables not declared in `inputs`",
                prompt=self.name,
                undeclared=sorted(used - declared),
                path=str(self.path),
            )
        if declared - used:
            raise ConfigurationError(
                "Prompt declares `inputs` that its body never uses",
                prompt=self.name,
                unused=sorted(declared - used),
                path=str(self.path),
            )

    def referenced_variables(self) -> set[str]:
        """Variable names appearing as `{name}` across all sections."""
        found: set[str] = set()
        formatter = string.Formatter()
        for _, content in self.sections:
            for _, field_name, _, _ in formatter.parse(content):
                if field_name:
                    # Ignore attribute/index access; templates use plain names.
                    found.add(field_name.split(".")[0].split("[")[0])
        return found

    # ------------------------------------------------------------------ #
    def render(self, **values: Any) -> RenderedPrompt:
        """Substitute `values` into the template.

        Every declared input must be supplied and no undeclared input may be:
        a silently-ignored extra argument usually means a caller was renamed and
        the prompt now has a stale placeholder.
        """
        supplied = set(values)
        declared = set(self.inputs)
        if missing := declared - supplied:
            raise ConfigurationError(
                "Missing prompt inputs", prompt=self.name, missing=sorted(missing)
            )
        if extra := supplied - declared:
            raise ConfigurationError(
                "Unexpected prompt inputs", prompt=self.name, unexpected=sorted(extra)
            )

        rendered: list[Message] = []
        for marker, content in self.sections:
            text = self._substitute(content, values)
            if marker == "system":
                rendered.append(Message.system(text))
            elif marker == "assistant":
                rendered.append(Message.assistant(text))
            else:
                rendered.append(Message.user(text))

        return RenderedPrompt(
            name=self.name,
            version=self.version,
            role=self.role,
            messages=tuple(rendered),
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )

    @staticmethod
    def _substitute(template: str, values: dict[str, Any]) -> str:
        """Single-pass `{name}` substitution.

        Uses `string.Formatter.vformat` over a mapping so that substituted
        content is inserted literally: a resume containing `{skills}` cannot
        cause a second round of substitution.
        """
        try:
            return string.Formatter().vformat(template, (), _SafeMapping(values))
        except (IndexError, KeyError) as exc:  # pragma: no cover - guarded above
            raise ConfigurationError(
                "Prompt substitution failed", detail=str(exc)
            ) from exc


class _SafeMapping(dict):  # type: ignore[type-arg]
    """Mapping that renders unknown keys as a visible marker rather than raising.

    Load-time validation makes this unreachable in normal operation; it exists
    so that a mistake surfaces in the output as `{{unknown:foo}}` instead of
    crashing a user request.
    """

    def __missing__(self, key: str) -> str:
        return f"{{{{unknown:{key}}}}}"


class PromptRegistry:
    """All prompts, loaded once and addressed by name."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = directory or TEMPLATE_DIR
        self._templates: dict[str, PromptTemplate] = {}
        self._load()

    def _load(self) -> None:
        if not self._directory.is_dir():
            raise ConfigurationError(
                "Prompt template directory not found", path=str(self._directory)
            )
        for path in sorted(self._directory.glob("*.prompt.md")):
            template = PromptTemplate.from_file(path)
            if template.name in self._templates:
                raise ConfigurationError(
                    "Duplicate prompt name", prompt=template.name, path=str(path)
                )
            self._templates[template.name] = template
        if not self._templates:
            raise ConfigurationError(
                "No prompt templates found", path=str(self._directory)
            )

    def get(self, name: str) -> PromptTemplate:
        template = self._templates.get(name)
        if template is None:
            raise ConfigurationError(
                "Unknown prompt", prompt=name, known=sorted(self._templates)
            )
        return template

    def render(self, name: str, **values: Any) -> RenderedPrompt:
        return self.get(name).render(**values)

    def names(self) -> list[str]:
        return sorted(self._templates)

    def manifest(self) -> list[dict[str, str]]:
        """Name/version/purpose table. Exposed at `GET /v1/admin/prompts`."""
        return [
            {
                "name": t.name,
                "version": t.version,
                "role": t.role,
                "purpose": t.purpose,
                "inputs": ", ".join(t.inputs),
            }
            for t in sorted(self._templates.values(), key=lambda t: t.name)
        ]

    def __len__(self) -> int:
        return len(self._templates)


@functools.lru_cache(maxsize=1)
def get_registry() -> PromptRegistry:
    """Process-wide registry. Templates are read once at first use."""
    return PromptRegistry()
