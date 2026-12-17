from __future__ import annotations

from pathlib import Path

import fitz

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "sample_documents"

DOCUMENTS = {
    "secure_federated_learning.pdf": [
        (
            "Secure Federated Learning for Hospitals\n\n"
            "Executive overview\n\n"
            "Federated learning trains a shared machine learning model without moving "
            "patient records out of participating hospitals. Each site computes local "
            "gradient updates and sends protected updates to a coordinating service. "
            "Secure aggregation prevents the coordinator from inspecting an individual "
            "hospital's update."
        ),
        (
            "Methodology and evaluation\n\n"
            "The study uses a convolutional neural network for medical image classification. "
            "Five simulated hospitals train for twenty communication rounds. Differential "
            "privacy adds calibrated noise before secure aggregation. Evaluation compares "
            "centralized training, isolated local training, and federated training using "
            "accuracy, recall, communication cost, and privacy budget."
        ),
        (
            "Results and limitations\n\n"
            "Federated training improves average recall over isolated local models while "
            "remaining slightly below centralized accuracy. The main limitations are "
            "non-identically distributed hospital data, network communication overhead, "
            "and reduced utility under strict privacy budgets. The study does not evaluate "
            "malicious participants or production-scale outages."
        ),
    ],
    "cloud_rag_platform.pdf": [
        (
            "A Cloud-Native Retrieval-Augmented Generation Platform\n\n"
            "Architecture overview\n\n"
            "The platform ingests technical PDF documents into object storage, extracts "
            "page-aware text, and indexes document chunks for semantic retrieval. A query "
            "service retrieves relevant passages before a language model generates an "
            "answer with file and page citations."
        ),
        (
            "Implementation approach\n\n"
            "Containerized ingestion workers run on Kubernetes and scale from a durable "
            "queue. Metadata is stored in PostgreSQL and embeddings are stored in a vector "
            "database. Hybrid search combines dense similarity with BM25 keyword ranking. "
            "A policy layer rejects answers when retrieval confidence is below a threshold."
        ),
        (
            "Operational findings and tradeoffs\n\n"
            "Autoscaling reduces processing latency during upload bursts. Hybrid retrieval "
            "improves exact identifier matching compared with dense search alone. Important "
            "tradeoffs include vector-index cost, model-provider latency, document access "
            "control, and the need to evaluate citation correctness continuously."
        ),
    ],
}


def generate_pdf(path: Path, pages: list[str]) -> None:
    document = fitz.open()
    for page_number, text in enumerate(pages, start=1):
        page = document.new_page(width=595, height=842)
        page.insert_text(
            (52, 42),
            f"Research Knowledge Base Sample | Page {page_number}",
            fontsize=8,
            color=(0.35, 0.39, 0.45),
        )
        page.insert_textbox(
            fitz.Rect(52, 78, 543, 780),
            text,
            fontsize=11,
            fontname="helv",
            lineheight=1.45,
        )
        page.draw_line((52, 58), (543, 58), color=(0.2, 0.45, 0.7), width=1)
    document.set_metadata(
        {
            "title": path.stem.replace("_", " ").title(),
            "author": "AI Research Assistant Demo",
            "subject": "Synthetic sample document for API demonstration",
        }
    )
    document.save(path)
    document.close()


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, pages in DOCUMENTS.items():
        target = OUTPUT_DIR / filename
        generate_pdf(target, pages)
        print(f"Created {target.relative_to(PROJECT_ROOT)}")

