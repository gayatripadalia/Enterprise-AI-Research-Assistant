from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.database.repository import Repository
from src.rag.qa_service import QuestionAnsweringService

from .dependencies import get_current_user, get_question_service, get_repository
from .schemas import QuestionRequest, QuestionResponse

router = APIRouter(prefix="/assistant", tags=["AI Assistant"])


@router.post(
    "/questions",
    response_model=QuestionResponse,
    summary="Ask a citation-grounded question with conversation memory",
)
async def ask_question(
    request: QuestionRequest,
    repository: Repository = Depends(get_repository),
    service: QuestionAnsweringService = Depends(get_question_service),
    user: dict = Depends(get_current_user),
):
    if request.document_ids:
        missing = [
            item
            for item in request.document_ids
            if repository.get_document(item, user["id"]) is None
        ]
        if missing:
            raise HTTPException(
                status_code=404, detail={"missing_document_ids": missing}
            )
    if request.session_id:
        session = repository.get_session(request.session_id)
        if session and session.get("user_id") != user["id"]:
            raise HTTPException(status_code=404, detail="Conversation not found")

    allowed_document_ids = request.document_ids or [
        document["id"] for document in repository.list_documents(user["id"])
    ]
    return await service.answer(
        query=request.query,
        session_id=request.session_id,
        document_ids=allowed_document_ids,
        top_k=request.top_k,
        mode=request.search_mode,
        user_id=user["id"],
    )
