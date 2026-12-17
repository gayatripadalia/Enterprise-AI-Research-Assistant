from __future__ import annotations

from .conftest import make_pdf_bytes

SECURITY_PAPER = """
Zero Trust Security Architecture

The system authenticates every device and user before granting access. Encryption
protects research data both at rest and in transit. Network intrusion detection
identifies anomalous traffic, while security teams patch known vulnerabilities.

The main limitation is operational complexity: policy design and continuous identity
verification require skilled administrators. A staged implementation reduces migration risk.
"""

CLOUD_PAPER = """
Elastic Cloud Research Platform

The implementation packages analysis services as containers orchestrated by Kubernetes.
Autoscaling adds compute nodes when experiment traffic increases. Managed databases
provide backups and observability, and serverless functions process intermittent events.

The approach improves scalability but creates cost-governance and vendor-dependency
tradeoffs. Teams mitigate these limitations with budgets and portable interfaces.
"""


def _upload(client, name: str, text: str) -> dict:
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", (name, make_pdf_bytes([text]), "application/pdf"))],
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["documents"][0]["id"]
    status = client.get(f"/api/v1/documents/{document_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "PROCESSED"
    return status.json()


def test_complete_upload_search_qa_summary_and_analytics_flow(client):
    security = _upload(client, "security-paper.pdf", SECURITY_PAPER)

    for mode in ("keyword", "semantic", "hybrid"):
        search = client.post(
            "/api/v1/search",
            json={
                "query": "How is research data protected?",
                "mode": mode,
                "top_k": 3,
            },
        )
        assert search.status_code == 200
        assert search.json()["results"]
        assert search.json()["results"][0]["page_number"] == 1

    question = client.post(
        "/api/v1/assistant/questions",
        json={
            "query": "How does the architecture protect research data?",
            "document_ids": [security["id"]],
        },
    )
    assert question.status_code == 200
    answer = question.json()
    assert answer["answer"] != (
        "I cannot determine the answer from the provided documents."
    )
    assert answer["citations"][0]["document_name"] == "security-paper.pdf"
    assert answer["citations"][0]["page_number"] == 1

    follow_up = client.post(
        "/api/v1/assistant/questions",
        json={
            "query": "What are its limitations?",
            "session_id": answer["session_id"],
            "document_ids": [security["id"]],
        },
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["session_id"] == answer["session_id"]

    summary = client.post(
        "/api/v1/analysis/summaries",
        json={"document_id": security["id"]},
    )
    assert summary.status_code == 200
    assert summary.json()["executive_summary"]
    assert summary.json()["bullet_points"]

    reprocess = client.post(f"/api/v1/documents/{security['id']}/reprocess")
    assert reprocess.status_code == 202
    assert client.get(f"/api/v1/documents/{security['id']}").json()["status"] == (
        "PROCESSED"
    )

    analytics = client.get("/api/v1/analytics")
    assert analytics.status_code == 200
    stats = analytics.json()
    assert stats["total_documents"] == 1
    assert stats["total_chunks"] >= 1
    assert stats["total_questions"] == 2
    assert stats["failed_documents"] == 0


def test_multi_document_comparison_and_delete(client):
    security = _upload(client, "security.pdf", SECURITY_PAPER)
    cloud = _upload(client, "cloud.pdf", CLOUD_PAPER)

    comparison = client.post(
        "/api/v1/analysis/comparisons",
        json={
            "document_ids": [security["id"], cloud["id"]],
            "focus": "Compare implementation approaches and limitations",
        },
    )
    assert comparison.status_code == 200, comparison.text
    payload = comparison.json()
    assert security["id"] in payload["document_ids"]
    assert cloud["id"] in payload["document_ids"]
    assert payload["citations"]

    deleted = client.delete(f"/api/v1/documents/{cloud['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/documents/{cloud['id']}").status_code == 404


def test_validation_and_duplicate_protection(client):
    invalid = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("notes.txt", b"not a pdf", "text/plain"))],
    )
    assert invalid.status_code == 415

    pdf = make_pdf_bytes([SECURITY_PAPER])
    first = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("first.pdf", pdf, "application/pdf"))],
    )
    assert first.status_code == 202
    duplicate = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("duplicate.pdf", pdf, "application/pdf"))],
    )
    assert duplicate.status_code == 409


def test_classification_prediction_api(client):
    response = client.post(
        "/api/v1/classifications/predict",
        json={
            "text": (
                "Kubernetes orchestrates containers and virtual machines across a "
                "scalable distributed cloud platform."
            )
        },
    )
    assert response.status_code == 200
    assert response.json()["category"] == "Cloud Computing"
    assert response.json()["provider"] in {"tensorflow", "keyword-fallback"}


def test_frontend_is_served_from_application_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Enterprise AI Research Assistant" in response.text
    assert 'id="root"' in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]

    robots = client.get("/robots.txt")
    assert robots.status_code == 200
    assert "User-agent: *" in robots.text


def test_account_lifecycle(client):
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["email"] == "researcher@example.com"

    duplicate = client.post(
        "/api/v1/auth/signup",
        json={
            "name": "Duplicate Researcher",
            "email": "researcher@example.com",
            "password": "Research456",
        },
    )
    assert duplicate.status_code == 409

    updated = client.patch(
        "/api/v1/auth/profile",
        json={"name": "Updated Researcher", "email": "updated@example.com"},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "Updated Researcher"

    changed = client.post(
        "/api/v1/auth/change-password",
        json={
            "current_password": "Research123",
            "new_password": "Updated456",
        },
    )
    assert changed.status_code == 200
    client.headers["Authorization"] = f"Bearer {changed.json()['access_token']}"

    logout = client.post("/api/v1/auth/logout")
    assert logout.status_code == 204
    assert client.get("/api/v1/auth/me").status_code == 401

    old_password = client.post(
        "/api/v1/auth/login",
        json={"email": "updated@example.com", "password": "Research123"},
    )
    assert old_password.status_code == 401
    new_password = client.post(
        "/api/v1/auth/login",
        json={"email": "updated@example.com", "password": "Updated456"},
    )
    assert new_password.status_code == 200


def test_accounts_cannot_access_each_others_documents(client):
    first_document = _upload(client, "private-research.pdf", SECURITY_PAPER)

    signup = client.post(
        "/api/v1/auth/signup",
        json={
            "name": "Second Researcher",
            "email": "second@example.com",
            "password": "Second123",
        },
    )
    assert signup.status_code == 201
    second_headers = {
        "Authorization": f"Bearer {signup.json()['access_token']}",
    }

    second_documents = client.get(
        "/api/v1/documents",
        headers=second_headers,
    )
    assert second_documents.status_code == 200
    assert second_documents.json() == []
    assert (
        client.get(
            f"/api/v1/documents/{first_document['id']}",
            headers=second_headers,
        ).status_code
        == 404
    )

    second_search = client.post(
        "/api/v1/search",
        headers=second_headers,
        json={"query": "research data protection", "mode": "hybrid"},
    )
    assert second_search.status_code == 200
    assert second_search.json()["results"] == []

    invalid_session = client.get(
        "/api/v1/documents",
        headers={"Authorization": "Bearer invalid"},
    )
    assert invalid_session.status_code == 401


def test_guest_workspace_can_be_used_and_converted(client):
    guest = client.post("/api/v1/auth/guest")
    assert guest.status_code == 201
    guest_payload = guest.json()
    assert guest_payload["user"]["is_guest"] is True
    guest_headers = {
        "Authorization": f"Bearer {guest_payload['access_token']}",
    }

    upload = client.post(
        "/api/v1/documents/upload",
        headers=guest_headers,
        files=[
            (
                "files",
                (
                    "guest-research.pdf",
                    make_pdf_bytes([CLOUD_PAPER]),
                    "application/pdf",
                ),
            )
        ],
    )
    assert upload.status_code == 202
    guest_document_id = upload.json()["documents"][0]["id"]
    guest_documents = client.get(
        "/api/v1/documents",
        headers=guest_headers,
    )
    assert [item["id"] for item in guest_documents.json()] == [guest_document_id]
    assert client.get("/api/v1/documents").json() == []

    converted = client.post(
        "/api/v1/auth/convert-guest",
        headers=guest_headers,
        json={
            "name": "Converted Researcher",
            "email": "converted@example.com",
            "password": "Converted123",
        },
    )
    assert converted.status_code == 200
    converted_payload = converted.json()
    assert converted_payload["user"]["is_guest"] is False
    assert converted_payload["user"]["email"] == "converted@example.com"
    assert (
        client.get("/api/v1/documents", headers=guest_headers).status_code == 401
    )

    converted_headers = {
        "Authorization": f"Bearer {converted_payload['access_token']}",
    }
    retained = client.get(
        "/api/v1/documents",
        headers=converted_headers,
    )
    assert [item["id"] for item in retained.json()] == [guest_document_id]
