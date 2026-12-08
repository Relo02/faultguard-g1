"""Correction step: after a diagnosis, rebuild the motion the robot would have shown
without the diagnosed fault, from the recorded telemetry alone."""

from . import builtin  # noqa: F401 - registers the repairs
from .base import Repair, RepairInput, RepairOutput
from .service import Correction, CorrectionService

__all__ = ["Repair", "RepairInput", "RepairOutput", "Correction", "CorrectionService"]
