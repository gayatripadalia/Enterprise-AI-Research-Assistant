from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from config.settings import Settings
from src.database.models import ProcessingStatus
from src.database.repository import Repository
from src.document_processing.pipeline import DocumentPipeline
from src.vector_store.manager import VectorIndexManager

from .dependencies import (
    get_current_user,
    get_pipeline,
    get_repository,
    get_settings_from_app,
    get_vector_index,
)
from .schemas import DocumentResponse, UploadResponse

router = APIRouter(prefix="/documents", tags=["Document Management"])
_SAFE_FILENAME = re.compile(r"[^a-zA-Z0-9._-]+")


def _public_document(document: dict) -> dict:
    return {
        key: document.get(key)
        for key in DocumentResponse.model_fields
    }


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=202,
    summary="Upload and enqueue one or more PDF documents",
)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="One or more PDF documents"),
    repository: Repository = Depends(get_repository),
    pipeline: DocumentPipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings_from_app),
    user: dict = Depends(get_current_user),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF is required")

    created: list[dict] = []
    max_bytes = settings.max_upload_mb * 1024 * 1024
    for upload in files:
        original_name = Path(upload.filename or "document.pdf").name
        if not original_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=415,
                detail=f"{original_name}: only PDF files are supported",
            )
        content = await upload.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{original_name}: file exceeds {settings.max_upload_mb} MB",
            )
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail=f"{original_name}: invalid PDF signature",
            )

        digest = hashlib.sha256(content).hexdigest()
        existing = repository.find_document_by_hash(digest, user["id"])
        if existing:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": f"{original_name}: document content already exists",
                    "document_id": existing["id"],
                },
            )

        document_id = str(uuid.uuid4())
        safe_name = _SAFE_FILENAME.sub("_", original_name).strip("._") or "document.pdf"
        storage_path = settings.upload_dir / f"{document_id}_{safe_name}"
        await asyncio.to_thread(storage_path.write_bytes, content)
        document = repository.create_document(
            document_id=document_id,
            name=original_name,
            storage_path=str(storage_path),
            sha256=digest,
            size_bytes=len(content),
            user_id=user["id"],
        )
        created.append(document)
        background_tasks.add_task(pipeline.process, document_id, storage_path)

    return {
        "message": "Upload accepted; document processing has been queued.",
        "documents": [_public_document(document) for document in created],
    }


@router.get("", response_model=list[DocumentResponse], summary="List documents")
def list_documents(
    repository: Repository = Depends(get_repository),
    user: dict = Depends(get_current_user),
):
    return [
        _public_document(item) for item in repository.list_documents(user["id"])
    ]


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document")
def get_document(
    document_id: str,
    repository: Repository = Depends(get_repository),
    user: dict = Depends(get_current_user),
):
    document = repository.get_document(document_id, user["id"])
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return _public_document(document)


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    status_code=202,
    summary="Re-run parsing, classification, chunking, and indexing",
)
def reprocess_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    repository: Repository = Depends(get_repository),
    pipeline: DocumentPipeline = Depends(get_pipeline),
    user: dict = Depends(get_current_user),
):
    document = repository.get_document(document_id, user["id"])
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    if not Path(document["storage_path"]).exists():
        raise HTTPException(status_code=409, detail="Stored PDF is missing")
    if document["status"] == ProcessingStatus.PROCESSING.value:
        raise HTTPException(status_code=409, detail="Document is already processing")
    repository.update_document_status(document_id, ProcessingStatus.PENDING)
    document = repository.get_document(document_id, user["id"])
    background_tasks.add_task(pipeline.process, document_id, document["storage_path"])
    return _public_document(document)


@router.delete("/{document_id}", status_code=204, summary="Delete a document")
def delete_document(
    document_id: str,
    repository: Repository = Depends(get_repository),
    vector_index: VectorIndexManager = Depends(get_vector_index),
    settings: Settings = Depends(get_settings_from_app),
    user: dict = Depends(get_current_user),
):
    document = repository.get_document(document_id, user["id"])
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    storage_path = Path(document["storage_path"]).resolve()
    upload_root = settings.upload_dir.resolve()
    if not storage_path.is_relative_to(upload_root):
        raise HTTPException(status_code=500, detail="Unsafe stored document path")
    storage_path.unlink(missing_ok=True)
    repository.delete_document(document_id)
    vector_index.rebuild()
