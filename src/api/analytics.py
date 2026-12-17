from __future__ import annotations

from fastapi import APIRouter, Depends

from src.database.repository import Repository

from .dependencies import get_current_user, get_repository
from .schemas import AnalyticsResponse

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "",
    response_model=AnalyticsResponse,
    summary="Get knowledge-base and query metrics",
)
def analytics(
    repository: Repository = Depends(get_repository),
    user: dict = Depends(get_current_user),
):
    return repository.analytics(user["id"])
