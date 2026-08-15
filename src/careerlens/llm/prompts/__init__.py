"""Versioned prompt assets.

Prompts live in `templates/*.prompt.md`, not in f-strings inside business logic.
Each file carries YAML front matter (name, version, role, inputs, purpose) and
the message sections it renders into. That buys three things:

* **Attribution.** Every `LLMResponse` records the prompt name and version, so
  an evaluation result maps to an exact prompt revision.
* **Review.** A prompt change shows up as a readable diff instead of being
  buried in a code change.
* **Validation.** The registry checks at render time that the variables the
  template declares are the variables it was given, so a renamed field fails
  loudly rather than rendering `{skills}` into the prompt verbatim.
"""

from careerlens.llm.prompts.registry import (
    PromptRegistry,
    PromptTemplate,
    RenderedPrompt,
    get_registry,
)

__all__ = [
    "PromptRegistry",
    "PromptTemplate",
    "RenderedPrompt",
    "get_registry",
]
