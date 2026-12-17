from __future__ import annotations

from datetime import UTC, datetime

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.database.repository import Repository
from src.security import hash_session_token

bearer_scheme = HTTPBearer(auto_error=False)


def get_repository(request: Request):
    return request.app.state.repository


def get_session_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def get_current_user(
    token: str = Depends(get_session_token),
    repository: Repository = Depends(get_repository),
) -> dict:
    user = repository.get_user_by_session(
        hash_session_token(token),
        datetime.now(UTC).isoformat(),
    )
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session is invalid or has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_pipeline(request: Request):
    return request.app.state.pipeline


def get_vector_index(request: Request):
    return request.app.state.vector_index


def get_question_service(request: Request):
    return request.app.state.question_service


def get_analysis_service(request: Request):
    return request.app.state.analysis_service


def get_classifier(request: Request):
    return request.app.state.classifier


def get_settings_from_app(request: Request):
    return request.app.state.settings
