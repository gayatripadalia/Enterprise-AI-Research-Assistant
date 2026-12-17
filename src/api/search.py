from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.database.repository import Repository
from src.vector_store.manager import VectorIndexManager

from .dependencies import get_current_user, get_repository, get_vector_index
from .schemas import SearchRequest, SearchResponse

router = APIRouter(prefix="/search", tags=["Retrieval"])


@router.post("", response_model=SearchResponse, summary="Search indexed document chunks")
def search(
    request: SearchRequest,
    repository: Repository = Depends(get_repository),
    vector_index: VectorIndexManager = Depends(get_vector_index),
    user: dict = Depends(get_current_user),
):
    if request.document_ids:
        missing = [
            document_id
            for document_id in request.document_ids
            if repository.get_document(document_id, user["id"]) is None
        ]
        if missing:
            raise HTTPException(
                status_code=404, detail={"missing_document_ids": missing}
            )
    allowed_document_ids = request.document_ids or [
        document["id"] for document in repository.list_documents(user["id"])
    ]
    results = vector_index.search(
        request.query,
        mode=request.mode,
        top_k=request.top_k,
        document_ids=allowed_document_ids,
    )
    return {
        "query": request.query,
        "mode": request.mode,
        "results": [
            {
                "chunk_id": result["id"],
                "document_id": result["document_id"],
                "document_name": result["document_name"],
                "page_number": result["page_number"],
                "text": result["text"],
                "score": result["score"],
                "semantic_score": result["semantic_score"],
                "keyword_score": result["keyword_score"],
            }
            for result in results
        ],
    }
