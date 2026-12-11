"""Native Graph structure collection with background attachment publication."""

from xpool.native import RuntimeRole

runtime_roles = frozenset({RuntimeRole.FFNAGENT})


def install() -> None:
    """Runtime metadata preparation and Native installation Hooks own collection."""
