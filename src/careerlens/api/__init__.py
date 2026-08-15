"""HTTP surface.

`create_app()` is the factory; everything else here supports it. Routes contain
no business logic -- they translate between the wire contract and a use case, so
the API and the Chainlit UI cannot diverge.
"""

from careerlens.api.app import create_app

__all__ = ["create_app"]
