'''Checks of the caller's input: a ValueError, which `python -O` keeps (an assert would vanish).'''


def require(condition, message: str):
    if not condition:
        raise ValueError(message)
