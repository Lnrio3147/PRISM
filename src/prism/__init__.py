"""PRISM: image-formation-guided spatial dual-field composition for ship classification."""
from .render import PRISMCompositor, sample_prior_fields, bank_checksum, FIELD_BANK_SHA256
__all__ = ["PRISMCompositor", "sample_prior_fields", "bank_checksum", "FIELD_BANK_SHA256"]
