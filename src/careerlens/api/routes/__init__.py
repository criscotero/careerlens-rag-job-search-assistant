"""HTTP routes.

Routes translate between the wire contract and a use case, and do nothing else.
Any logic that appears in a route is logic the Chainlit UI cannot reuse and the
test suite has to go through HTTP to reach.
"""

from careerlens.api.routes import admin, health, letters, profile, search

__all__ = ["admin", "health", "letters", "profile", "search"]
