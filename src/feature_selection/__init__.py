"""Supervised feature selection implemented with NumPy and pandas."""

from .base import BaseSelector
from .embedded import L1LogisticSelector, LassoSelector
from .filter import MRMR
from .models import LinearRegression, LogisticRegression
from .wrapper import RFECV

__version__ = "0.1.0"
__all__ = [
    "MRMR",
    "RFECV",
    "BaseSelector",
    "L1LogisticSelector",
    "LassoSelector",
    "LinearRegression",
    "LogisticRegression",
]
