from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config.settings import Settings, get_settings
from src.api import analysis, analytics, assistant, auth, classification, documents, search
from src.database.repository import Repository
from src.document_processing import DocumentPipeline, PageAwareChunker, PDFParser
from src.ml import DocumentClassifier
from src.rag import AnalysisService, QuestionAnsweringService
from src.rag.llm import build_llm_client
from src.vector_store import VectorIndexManager

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    active_settings.ensure_directories()
    logging.basicConfig(
        level=getattr(logging, active_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repository = Repository(active_settings.database_path)
        repository.initialize()
        vector_index = VectorIndexManager(repository, active_settings.vector_db_dir)
        vector_index.load_or_rebuild()
        classifier = DocumentClassifier(
            active_settings.model_path, active_settings.labels_path
        )
        llm = build_llm_client(active_settings)
        pipeline = DocumentPipeline(
            repository=repository,
            parser=PDFParser(),
            chunker=PageAwareChunker(
                active_settings.chunk_size, active_settings.chunk_overlap
            ),
            classifier=classifier,
            vector_index=vector_index,
        )

        app.state.settings = active_settings
        app.state.repository = repository
        app.state.vector_index = vector_index
        app.state.classifier = classifier
        app.state.pipeline = pipeline
        app.state.question_service = QuestionAnsweringService(
            repository, vector_index, llm, active_settings
        )
        app.state.analysis_service = AnalysisService(repository, vector_index, llm)
        yield

    app = FastAPI(
        title=active_settings.app_name,
        version="1.0.0",
        description=(
            "Production-oriented PDF ingestion, hybrid retrieval, grounded question "
            "answering, analysis, TensorFlow classification, and analytics API."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), geolocation=(), microphone=()",
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            (
                "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; "
                "form-action 'self'; object-src 'none'; script-src 'self'; "
                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                "font-src 'self' https://fonts.gstatic.com; "
                "img-src 'self' data:; connect-src 'self'"
            ),
        )
        if active_settings.environment.lower() == "production":
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
        return response

    @app.get("/health", tags=["System"], summary="Service health check")
    def health():
        return {"status": "healthy", "version": "1.0.0"}

    for router in (
        auth.router,
        documents.router,
        search.router,
        assistant.router,
        analysis.router,
        classification.router,
        analytics.router,
    ):
        app.include_router(router, prefix=active_settings.api_prefix)

    if FRONTEND_DIST.exists():
        assets_directory = FRONTEND_DIST / "assets"
        if assets_directory.exists():
            app.mount("/assets", StaticFiles(directory=assets_directory), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        def frontend():
            return FileResponse(FRONTEND_DIST / "index.html")

        @app.get("/{requested_path:path}", include_in_schema=False)
        def frontend_route(requested_path: str):
            if requested_path.startswith(("api/", "docs", "redoc", "openapi.json", "health")):
                raise HTTPException(status_code=404, detail="Not Found")

            dist_root = FRONTEND_DIST.resolve()
            candidate = (FRONTEND_DIST / requested_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        def frontend_not_built():
            return JSONResponse(
                {
                    "message": "Frontend build not found.",
                    "instructions": "Run `cd frontend && npm install && npm run build`.",
                    "api_docs": "/docs",
                }
            )

    return app


app = create_app()
