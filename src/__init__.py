"""Clinical ICU NLP - Privacy-preserving clinical text processing."""

__version__ = "1.0.0"
__author__ = "Your Name"
__license__ = "MIT"

from src.pipeline.processor import ClinicalNLPPipeline
from src.data.deidentifier import AustralianDeIdentifier

__all__ = [
    "ClinicalNLPPipeline",
    "AustralianDeIdentifier",
]