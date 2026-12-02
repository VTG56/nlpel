"""Firestore persistence service for Phase 7 Analysis History."""

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import uuid

import firebase_admin
from firebase_admin import credentials, firestore as admin_firestore
from google.api_core.exceptions import GoogleAPIError
from google.auth.credentials import AnonymousCredentials
from google.cloud import firestore

from app.config import get_settings
from app.schemas import (
    HistoryRecordResponse,
    HistorySaveRequest,
    HistorySummaryItem,
)


class FirestoreUnavailableError(RuntimeError):
    """Raised when Firestore (live or emulator) cannot be reached or initialized."""


def _derive_title(payload: HistorySaveRequest) -> str:
    if payload.title and payload.title.strip():
        return payload.title.strip()[:120]
    if payload.filename and payload.filename.strip():
        return payload.filename.strip()[:120]
    first_line = next(
        (line.strip() for line in payload.original_text.splitlines() if line.strip()),
        "Untitled Analysis",
    )
    return first_line[:72] + ("..." if len(first_line) > 72 else "")


def _format_timestamp(ts_value: Any) -> str:
    if isinstance(ts_value, datetime):
        return ts_value.astimezone(timezone.utc).isoformat()
    if hasattr(ts_value, "isoformat"):
        return ts_value.isoformat()
    return str(ts_value or datetime.now(timezone.utc).isoformat())


class FirestoreHistoryStore:
    """Manages session-scoped analysis documents in Firestore."""

    def __init__(self):
        self.backend_dir = Path(__file__).resolve().parent.parent.parent.parent
        self._client = None
        self._storage_mode = "uninitialized"

    def _get_client(self) -> Tuple[firestore.Client, str]:
        if self._client is not None:
            return self._client, self._storage_mode

        settings = get_settings()
        cred_path_raw = settings.firebase_credentials_path.strip()

        if cred_path_raw:
            cred_path = Path(cred_path_raw)
            if not cred_path.is_absolute():
                cred_path = (self.backend_dir / cred_path).resolve()
            if not cred_path.exists():
                raise FirestoreUnavailableError(
                    f"Firebase credentials file not found at: {cred_path}"
                )
            os.environ.pop("FIRESTORE_EMULATOR_HOST", None)
            try:
                if not firebase_admin._apps:
                    cred = credentials.Certificate(str(cred_path))
                    firebase_admin.initialize_app(
                        cred, {"projectId": settings.firebase_project_id}
                    )
                self._client = admin_firestore.client()
                self._storage_mode = "firebase"
                return self._client, self._storage_mode
            except Exception as exc:
                raise FirestoreUnavailableError(
                    f"Failed to initialize live Firebase Firestore: {exc}"
                ) from exc

        emulator_host = (
            settings.firestore_emulator_host.strip()
            or os.environ.get("FIRESTORE_EMULATOR_HOST", "").strip()
        )
        if emulator_host:
            os.environ["FIRESTORE_EMULATOR_HOST"] = emulator_host
            try:
                self._client = firestore.Client(
                    project=settings.firebase_project_id,
                    credentials=AnonymousCredentials(),
                )
                self._storage_mode = f"emulator ({emulator_host})"
                return self._client, self._storage_mode
            except Exception as exc:
                raise FirestoreUnavailableError(
                    f"Failed to connect to Firestore emulator at {emulator_host}: {exc}"
                ) from exc

        raise FirestoreUnavailableError(
            "Firestore is not configured. Set FIREBASE_CREDENTIALS_PATH or FIRESTORE_EMULATOR_HOST."
        )

    @property
    def storage_mode(self) -> str:
        _, mode = self._get_client()
        return mode

    def _collection(self):
        client, _ = self._get_client()
        settings = get_settings()
        return client.collection(settings.firestore_collection)

    def save_analysis(
        self, session_id: str, payload: HistorySaveRequest
    ) -> HistoryRecordResponse:
        article_id = uuid.uuid4().hex
        title = _derive_title(payload)
        created_at_iso = datetime.now(timezone.utc).isoformat()

        doc_data: Dict[str, Any] = {
            "article_id": article_id,
            "session_id": session_id,
            "title": title,
            "input_type": "file" if payload.input_type == "file" else "pasted",
            "filename": payload.filename,
            "created_at": firestore.SERVER_TIMESTAMP,
            "created_at_iso": created_at_iso,
            "original_text": payload.original_text,
            "analysis": payload.analysis.model_dump(),
            "neutral_rewrite": (
                payload.neutral_rewrite.model_dump()
                if payload.neutral_rewrite is not None
                else None
            ),
            "arguments": (
                payload.arguments.model_dump()
                if payload.arguments is not None
                else None
            ),
            "fallacies": (
                payload.fallacies.model_dump()
                if payload.fallacies is not None
                else None
            ),
        }

        try:
            self._collection().document(article_id).set(doc_data, timeout=5.0)
        except Exception as exc:
            raise FirestoreUnavailableError(f"Firestore save failed: {exc}") from exc

        return HistoryRecordResponse(
            id=article_id,
            title=title,
            input_type=doc_data["input_type"],
            filename=payload.filename,
            created_at=created_at_iso,
            original_text=payload.original_text,
            analysis=payload.analysis,
            neutral_rewrite=payload.neutral_rewrite,
            arguments=payload.arguments,
            fallacies=payload.fallacies,
        )

    def list_analyses(self, session_id: str) -> Tuple[List[HistorySummaryItem], str]:
        try:
            coll = self._collection()
            mode = self._storage_mode
            docs = list(
                coll.where("session_id", "==", session_id).stream(timeout=5.0)
            )
        except GoogleAPIError as exc:
            raise FirestoreUnavailableError(f"Firestore query failed: {exc}") from exc
        except Exception as exc:
            raise FirestoreUnavailableError(f"Firestore unavailable: {exc}") from exc

        items: List[HistorySummaryItem] = []
        for snap in docs:
            d = snap.to_dict() or {}
            analysis = d.get("analysis") or {}
            text = d.get("original_text") or ""
            created = d.get("created_at_iso") or _format_timestamp(d.get("created_at"))
            items.append(
                HistorySummaryItem(
                    id=snap.id,
                    title=d.get("title") or "Untitled Analysis",
                    input_type=d.get("input_type") or "pasted",
                    filename=d.get("filename"),
                    created_at=created,
                    model_version=analysis.get("model_version") or "unknown",
                    span_count=len(analysis.get("detections") or []),
                    has_rewrite=d.get("neutral_rewrite") is not None,
                    has_arguments=d.get("arguments") is not None,
                    has_fallacies=d.get("fallacies") is not None,
                    preview_text=text[:140] + ("..." if len(text) > 140 else ""),
                )
            )

        items.sort(key=lambda item: item.created_at, reverse=True)
        return items, mode

    def get_analysis(self, session_id: str, analysis_id: str) -> HistoryRecordResponse:
        try:
            snap = self._collection().document(analysis_id).get(timeout=5.0)
        except Exception as exc:
            raise FirestoreUnavailableError(f"Firestore read failed: {exc}") from exc

        if not snap.exists:
            raise KeyError("Analysis record not found.")

        d = snap.to_dict() or {}
        if d.get("session_id") != session_id:
            raise PermissionError("You do not have permission to access this analysis.")

        created = d.get("created_at_iso") or _format_timestamp(d.get("created_at"))
        return HistoryRecordResponse(
            id=snap.id,
            title=d.get("title") or "Untitled Analysis",
            input_type=d.get("input_type") or "pasted",
            filename=d.get("filename"),
            created_at=created,
            original_text=d.get("original_text") or "",
            analysis=d["analysis"],
            neutral_rewrite=d.get("neutral_rewrite"),
            arguments=d.get("arguments"),
            fallacies=d.get("fallacies"),
        )

    def delete_analysis(self, session_id: str, analysis_id: str) -> None:
        try:
            doc_ref = self._collection().document(analysis_id)
            snap = doc_ref.get(timeout=5.0)
        except Exception as exc:
            raise FirestoreUnavailableError(f"Firestore read failed: {exc}") from exc

        if not snap.exists:
            raise KeyError("Analysis record not found.")

        d = snap.to_dict() or {}
        if d.get("session_id") != session_id:
            raise PermissionError("You do not have permission to delete this analysis.")

        try:
            doc_ref.delete(timeout=5.0)
        except Exception as exc:
            raise FirestoreUnavailableError(f"Firestore delete failed: {exc}") from exc
