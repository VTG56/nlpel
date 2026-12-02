from fastapi import APIRouter, HTTPException, Request, Response, status

from app.schemas import (
    HistoryDeleteResponse,
    HistoryListResponse,
    HistoryRecordResponse,
    HistorySaveRequest,
)
from app.services.history.session import attach_session_cookie, resolve_session
from app.services.history.store import FirestoreHistoryStore, FirestoreUnavailableError

router = APIRouter()
_history_store: FirestoreHistoryStore | None = None


def get_history_store() -> FirestoreHistoryStore:
    global _history_store
    if _history_store is None:
        _history_store = FirestoreHistoryStore()
    return _history_store


@router.get("", response_model=HistoryListResponse)
async def list_history(request: Request, response: Response):
    session_id, is_new = resolve_session(request)
    if is_new:
        attach_session_cookie(response, session_id)

    try:
        items, storage_mode = get_history_store().list_analyses(session_id)
    except FirestoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    return HistoryListResponse(items=items, storage_mode=storage_mode)


@router.post("", response_model=HistoryRecordResponse, status_code=status.HTTP_201_CREATED)
async def save_history(
    payload: HistorySaveRequest,
    request: Request,
    response: Response,
):
    if not payload.original_text.strip():
        raise HTTPException(status_code=400, detail="Original text cannot be empty.")

    session_id, is_new = resolve_session(request)
    if is_new:
        attach_session_cookie(response, session_id)

    try:
        return get_history_store().save_analysis(session_id, payload)
    except FirestoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )


@router.get("/{analysis_id}", response_model=HistoryRecordResponse)
async def get_history_item(
    analysis_id: str,
    request: Request,
    response: Response,
):
    session_id, is_new = resolve_session(request)
    if is_new:
        attach_session_cookie(response, session_id)

    try:
        return get_history_store().get_analysis(session_id, analysis_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FirestoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )


@router.delete("/{analysis_id}", response_model=HistoryDeleteResponse)
async def delete_history_item(
    analysis_id: str,
    request: Request,
    response: Response,
):
    session_id, is_new = resolve_session(request)
    if is_new:
        attach_session_cookie(response, session_id)

    try:
        get_history_store().delete_analysis(session_id, analysis_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FirestoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    return HistoryDeleteResponse(deleted=True, id=analysis_id)
