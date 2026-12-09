"""Typed exceptions. The API turns each one into a JSON error with its status code."""
from __future__ import annotations

from typing import Any


class DataIntelError(Exception):
    status_code = 400
    code = "error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.details}


class IngestionError(DataIntelError):
    status_code = 422
    code = "ingestion_failed"


class UnsupportedFormatError(IngestionError):
    status_code = 415
    code = "unsupported_format"


class DatasetNotFoundError(DataIntelError):
    status_code = 404
    code = "dataset_not_found"


class JobNotFoundError(DataIntelError):
    status_code = 404
    code = "job_not_found"


class AnalysisError(DataIntelError):
    status_code = 422
    code = "analysis_failed"


class SQLRejectedError(DataIntelError):
    status_code = 403
    code = "sql_rejected"


class SQLExecutionError(DataIntelError):
    status_code = 400
    code = "sql_execution_failed"


class LLMUnavailableError(DataIntelError):
    status_code = 503
    code = "llm_unavailable"
