"""Small text helpers shared across modules."""


def pretty_label(name: str) -> str:
    """'Corn_(maize)___Common_rust_' -> 'Corn (maize) - Common rust'."""
    return " ".join(name.replace("___", " - ").replace("_", " ").split())
