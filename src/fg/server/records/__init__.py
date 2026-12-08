"""Fault records: persistent lifecycle of confirmed faults (FR42-FR47)."""

from .model import FaultRecord, RecordError
from .service import FaultRecordService, IFaultRecords
from .states import STATES, RecordStateBase

__all__ = ["FaultRecord", "FaultRecordService", "IFaultRecords", "RecordError", "RecordStateBase", "STATES"]
