"""Sub-Domain A training & evaluation contract laws (LAW-A01..LAW-A14)."""

from halo_contracts.laws.training_laws import (
    TRAINING_LAWS,
    RegisteredLaw,
    check_run_contract,
)

__all__ = ["TRAINING_LAWS", "RegisteredLaw", "check_run_contract"]
