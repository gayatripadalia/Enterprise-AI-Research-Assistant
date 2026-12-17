from __future__ import annotations

import secrets
import sqlite3
import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Response, status

from src.database.repository import Repository
from src.security import (
    create_session_token,
    hash_password,
    hash_session_token,
    verify_password,
)

from .dependencies import get_current_user, get_repository, get_session_token
from .schemas import (
    AuthResponse,
    GuestConversionRequest,
    LoginRequest,
    PasswordChangeRequest,
    ProfileUpdateRequest,
    SignupRequest,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _public_user(user: dict) -> dict:
    return {key: user.get(key) for key in UserResponse.model_fields}


def _create_session(
    repository: Repository,
    user: dict,
    *,
    lifetime: timedelta | None = None,
) -> dict:
    token, token_hash, expires_at = create_session_token(lifetime=lifetime)
    repository.create_auth_session(
        token_hash=token_hash,
        user_id=user["id"],
        expires_at=expires_at,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": _public_user(user),
    }


@router.post(
    "/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account and authenticated session",
)
def signup(
    request: SignupRequest,
    repository: Repository = Depends(get_repository),
):
    if repository.find_user_by_email(request.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    password_hash, password_salt = hash_password(request.password)
    try:
        user = repository.create_user(
            user_id=str(uuid.uuid4()),
            name=request.name,
            email=request.email,
            password_hash=password_hash,
            password_salt=password_salt,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        ) from exc

    if repository.count_users() == 1:
        repository.claim_unowned_documents(user["id"])
    repository.mark_user_login(user["id"])
    user = repository.get_user(user["id"])
    return _create_session(repository, user)


@router.post(
    "/guest",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an isolated 24-hour guest workspace",
)
def guest(repository: Repository = Depends(get_repository)):
    user_id = str(uuid.uuid4())
    password_hash, password_salt = hash_password(secrets.token_urlsafe(32))
    user = repository.create_user(
        user_id=user_id,
        name="Guest Researcher",
        email=f"guest-{user_id}@local.invalid",
        password_hash=password_hash,
        password_salt=password_salt,
        is_guest=True,
    )
    repository.mark_user_login(user["id"])
    user = repository.get_user(user["id"])
    return _create_session(repository, user, lifetime=timedelta(hours=24))


@router.post(
    "/login",
    response_model=AuthResponse,
    summary="Authenticate with email and password",
)
def login(
    request: LoginRequest,
    repository: Repository = Depends(get_repository),
):
    user = repository.find_user_by_email(request.email)
    valid = user and verify_password(
        request.password,
        user["password_hash"],
        user["password_salt"],
    )
    if not valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email or password is incorrect",
            headers={"WWW-Authenticate": "Bearer"},
        )

    repository.mark_user_login(user["id"])
    user = repository.get_user(user["id"])
    return _create_session(repository, user)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get the authenticated account",
)
def me(user: dict = Depends(get_current_user)):
    return _public_user(user)


@router.patch(
    "/profile",
    response_model=UserResponse,
    summary="Update account profile",
)
def update_profile(
    request: ProfileUpdateRequest,
    user: dict = Depends(get_current_user),
    repository: Repository = Depends(get_repository),
):
    if user.get("is_guest"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Convert the guest workspace before editing its profile",
        )
    existing = repository.find_user_by_email(request.email)
    if existing and existing["id"] != user["id"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )
    try:
        updated = repository.update_user_profile(
            user["id"],
            name=request.name,
            email=request.email,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        ) from exc
    return _public_user(updated)


@router.post(
    "/change-password",
    response_model=AuthResponse,
    summary="Change the password and rotate all sessions",
)
def change_password(
    request: PasswordChangeRequest,
    user: dict = Depends(get_current_user),
    repository: Repository = Depends(get_repository),
):
    if user.get("is_guest"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Convert the guest workspace before setting a password",
        )
    if not verify_password(
        request.current_password,
        user["password_hash"],
        user["password_salt"],
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect",
        )
    if request.current_password == request.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Choose a password you have not used for this session",
        )

    password_hash, password_salt = hash_password(request.new_password)
    repository.update_user_password(
        user["id"],
        password_hash=password_hash,
        password_salt=password_salt,
    )
    repository.delete_user_sessions(user["id"])
    updated = repository.get_user(user["id"])
    return _create_session(repository, updated)


@router.post(
    "/convert-guest",
    response_model=AuthResponse,
    summary="Convert the current guest workspace into a permanent account",
)
def convert_guest(
    request: GuestConversionRequest,
    user: dict = Depends(get_current_user),
    repository: Repository = Depends(get_repository),
):
    if not user.get("is_guest"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This workspace already belongs to a permanent account",
        )
    if repository.find_user_by_email(request.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    password_hash, password_salt = hash_password(request.password)
    try:
        updated = repository.convert_guest_account(
            user["id"],
            name=request.name,
            email=request.email,
            password_hash=password_hash,
            password_salt=password_salt,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        ) from exc

    repository.delete_user_sessions(user["id"])
    return _create_session(repository, updated)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="End the current authenticated session",
)
def logout(
    token: str = Depends(get_session_token),
    _user: dict = Depends(get_current_user),
    repository: Repository = Depends(get_repository),
):
    repository.delete_auth_session(hash_session_token(token))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
