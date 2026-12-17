from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.database.repository import Repository
from src.rag.analysis import AnalysisService

from .dependencies import get_analysis_service, get_current_user, get_repository
from .schemas import (
    ComparisonRequest,
    ComparisonResponse,
    SummaryRequest,
    SummaryResponse,
)

router = APIRouter(prefix="/analysis", tags=["Document Analysis"])


@router.post(
    "/summaries",
    response_model=SummaryResponse,
    summary="Generate a four-tier grounded document summary",
)
async def summarize(
    request: SummaryRequest,
    service: AnalysisService = Depends(get_analysis_service),
    repository: Repository = Depends(get_repository),
    user: dict = Depends(get_current_user),
):
    if repository.get_document(request.document_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        return await service.summarize(request.document_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/comparisons",
    response_model=ComparisonResponse,
    summary="Compare evidence from two or more documents",
)
async def compare(
    request: ComparisonRequest,
    service: AnalysisService = Depends(get_analysis_service),
    repository: Repository = Depends(get_repository),
    user: dict = Depends(get_current_user),
):
    missing = [
        document_id
        for document_id in request.document_ids
        if repository.get_document(document_id, user["id"]) is None
    ]
    if missing:
        raise HTTPException(status_code=404, detail={"missing_document_ids": missing})
    try:
        return await service.compare(request.document_ids, request.focus)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
