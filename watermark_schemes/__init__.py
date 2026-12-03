"""Inspectable watermark-scheme implementations used by WISE."""

from .kgw import KGWLogitsProcessor, KGW_PROFILE, build_kgw_processor, detect, validate_parameters
from .synthid_text import (
    SYNTHID_PROFILE,
    SynthIDWeightedMeanDetector,
    build_watermarking_config as build_synthid_watermarking_config,
    validate_parameters as validate_synthid_parameters,
)

__all__ = [
    "KGWLogitsProcessor",
    "KGW_PROFILE",
    "build_kgw_processor",
    "detect",
    "validate_parameters",
    "SYNTHID_PROFILE",
    "SynthIDWeightedMeanDetector",
    "build_synthid_watermarking_config",
    "validate_synthid_parameters",
]
