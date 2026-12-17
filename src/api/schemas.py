from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.database.models import SearchMode

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _clean_name(value: str) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) < 2:
        raise ValueError("Name must contain at least 2 characters")
    return cleaned


def _normalize_email(value: str) -> str:
    normalized = value.strip().lower()
    if not _EMAIL_PATTERN.fullmatch(normalized):
        raise ValueError("Enter a valid email address")
    return normalized


def _validate_password(value: str) -> str:
    if not any(character.isalpha() for character in value):
        raise ValueError("Password must include at least one letter")
    if not any(character.isdigit() for character in value):
        raise ValueError("Password must include at least one number")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignupRequest(StrictModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    _name = field_validator("name")(_clean_name)
    _email = field_validator("email")(_normalize_email)
    _password = field_validator("password")(_validate_password)


class LoginRequest(StrictModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)

    _email = field_validator("email")(_normalize_email)


class UserResponse(BaseModel):
    id: str
    name: str
    email: str
    created_at: str
    last_login_at: str | None = None
    is_guest: bool = False


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: str
    user: UserResponse


class ProfileUpdateRequest(StrictModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)

    _name = field_validator("name")(_clean_name)
    _email = field_validator("email")(_normalize_email)


class PasswordChangeRequest(StrictModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)

    _new_password = field_validator("new_password")(_validate_password)


class GuestConversionRequest(StrictModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    _name = field_validator("name")(_clean_name)
    _email = field_validator("email")(_normalize_email)
    _password = field_validator("password")(_validate_password)


class DocumentResponse(BaseModel):
    id: str
    name: str
    uploaded_at: str
    size_bytes: int
    total_pages: int
    total_chunks: int
    status: str
    category: str | None = None
    category_confidence: float | None = None
    classifier_provider: str | None = None
    error_message: str | None = None


class UploadResponse(BaseModel):
    message: str
    documents: list[DocumentResponse]


class SearchRequest(StrictModel):
    query: str = Field(min_length=2, max_length=2000)
    mode: SearchMode = SearchMode.HYBRID
    document_ids: list[str] | None = None
    top_k: int = Field(default=4, ge=1, le=20)


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    score: float
    semantic_score: float
    keyword_score: float


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    results: list[SearchResult]


class QuestionRequest(StrictModel):
    query: str = Field(min_length=2, max_length=4000)
    session_id: str | None = Field(default=None, max_length=100)
    document_ids: list[str] | None = None
    top_k: int = Field(default=4, ge=1, le=20)
    search_mode: SearchMode = SearchMode.HYBRID


class Citation(BaseModel):
    document_id: str
    document_name: str
    page_number: int


class RetrievedContext(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    score: float


class QuestionResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    retrieved_context: list[RetrievedContext]
    confidence_score: float


class SummaryRequest(StrictModel):
    document_id: str = Field(min_length=1)


class SummaryResponse(BaseModel):
    document_id: str
    document_name: str
    provider: str
    executive_summary: str
    technical_summary: str
    bullet_points: list[str]
    key_takeaways: list[str]


class ComparisonRequest(StrictModel):
    document_ids: list[str] = Field(min_length=2, max_length=10)
    focus: str | None = Field(default=None, min_length=2, max_length=1000)

    @field_validator("document_ids")
    @classmethod
    def unique_documents(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("document_ids must be unique")
        return value


class ComparisonResponse(BaseModel):
    document_ids: list[str]
    focus: str | None
    provider: str
    comparison: str
    citations: list[Citation]


class ClassificationRequest(StrictModel):
    text: str = Field(min_length=20, max_length=50_000)


class ClassificationResponse(BaseModel):
    category: str
    confidence: float
    provider: str


class AnalyticsResponse(BaseModel):
    total_documents: int
    processed_documents: int
    processing_documents: int
    failed_documents: int
    total_chunks: int
    total_embeddings: int
    total_questions: int
    answered_questions: int
    category_distribution: list[dict[str, Any]]
    top_queried_documents: list[dict[str, Any]]
