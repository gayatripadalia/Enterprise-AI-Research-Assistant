from __future__ import annotations

from fastapi import APIRouter, Depends

from src.ml.predictor import DocumentClassifier

from .dependencies import get_classifier, get_current_user
from .schemas import ClassificationRequest, ClassificationResponse

router = APIRouter(prefix="/classifications", tags=["Machine Learning"])


@router.post(
    "/predict",
    response_model=ClassificationResponse,
    summary="Predict a technical domain from document text",
)
def predict(
    request: ClassificationRequest,
    classifier: DocumentClassifier = Depends(get_classifier),
    _user: dict = Depends(get_current_user),
):
    return classifier.predict(request.text)
