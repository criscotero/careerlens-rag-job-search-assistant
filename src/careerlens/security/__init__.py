"""Untrusted-input handling and deterministic output policies.

The security model in one sentence: the LLM is never asked to enforce anything.
Sanitisation makes injection unlikely, and the policies in `policies.py` make a
compromised answer detectable in code. See docs/security.md for the full threat
model.
"""

from careerlens.security.policies import (
    PolicyVerdict,
    check_citation_grounding,
    check_claim_support,
    enforce_grounding,
)
from careerlens.security.sanitization import (
    detect_injection_markers,
    sanitize_untrusted,
    truncate_middle,
)
from careerlens.security.validation import (
    extract_text_from_pdf,
    validate_job_id,
    validate_query,
    validate_resume_text,
    validate_session_id,
)

__all__ = [
    "PolicyVerdict",
    "check_citation_grounding",
    "check_claim_support",
    "detect_injection_markers",
    "enforce_grounding",
    "extract_text_from_pdf",
    "sanitize_untrusted",
    "truncate_middle",
    "validate_job_id",
    "validate_query",
    "validate_resume_text",
    "validate_session_id",
]
