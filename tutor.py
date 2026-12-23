"""Compatibility import for existing clients."""
import sys
from app import rag
sys.modules[__name__] = rag
