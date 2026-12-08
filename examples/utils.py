from collections.abc import Mapping, Sequence
from typing import Any


def calculate_average(numbers: Sequence[float]) -> float:
    """Return the arithmetic mean of a sequence of numbers.

    Args:
        numbers: A sized iterable of numeric values (e.g. a list or tuple).

    Returns:
        The average of the values as a float, or 0.0 if ``numbers`` is
        empty or falsy.
    """
    if not numbers:
        return 0.0
    total: float = 0
    for num in numbers:
        total += num
    return total / len(numbers)

def get_user_name(user: Mapping[str, Any] | None) -> str:
    """Return a user's name in uppercase.

    Args:
        user: A dict-like object that may contain a ``"name"`` key.

    Returns:
        The value of ``user["name"]`` converted to uppercase, or an empty
        string if ``user`` is falsy or the name is missing or not a string.
    """
    if not user:
        return ""
    name = user.get("name")
    if not isinstance(name, str):
        return ""
    return name.upper()
