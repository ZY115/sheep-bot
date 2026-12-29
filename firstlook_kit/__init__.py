"""A standalone CPU adviser for one already-approved ordinary action."""
from ._native import library, prepare
from .api import Advice, OneFlex

__version__ = "1.0.0"
__all__ = ["Advice", "OneFlex", "library", "prepare"]
