"""Regression tests for triage safety and patient isolation."""
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agents.mediator_agent import MediatorAgent
from api.app import app
from schemas import RiskLevel

client = TestClient(app)


def submit(symptoms, patient=None):
    patient = patient or f"p-{uuid4().hex[:8]}"
    body = {"patient_info": {"patient_id": patient}, "symptoms": symptoms, "surgery_protocol": "knee arthroscopy"}
    return client.post("/api/patient/submit", json=body).json()


@pytest.mark.parametrize(
    "symptoms,risk",
    [
        ("I can't breathe", "Critical"),
        ("I fainted this morning", "Critical"),
        ("shortness of breath", "Critical"),
        ("عندي الم في الصدر", "Critical"),
        ("اغماء", "Critical"),
        ("pus from the wound", "High"),
        ("walked around campus, pushed a little", "Low"),
        ("no fever, no chest pain", "Low"),
        ("Any better? No\nChest pain since this morning", "Critical"),
        ("Wound check - no\nheavy bleeding since 3am", "Critical"),
        ("I can not breathe", "Critical"),
        ("trouble breathing", "Critical"),
        ("pain in my chest", "Critical"),
        ("I can't stop the bleeding", "Critical"),
        ("مش قادر اتنفس", "Critical"),
        ("faint redness around the incision", "Moderate"),
    ],
)
def test_warning_signs(symptoms, risk):
    assert submit(symptoms)["risk_level"] == risk


def test_rules_read_the_patients_words_even_if_structuring_drops_them():
    agent = MediatorAgent()
    from schemas import StructuredPatientData

    empty = StructuredPatientData(
        patient_info={}, surgery_protocol=[], parsed_symptoms=[], medications_list=[],
        images_descriptions=[], documents_descriptions=[],
    )
    assert agent.process_structured_data(empty, reported="chest pain").risk_level == RiskLevel.CRITICAL


def test_doctor_feedback_is_never_applied_to_another_patient():
    submit("fever", "iso-a")
    response = client.post("/api/doctor/feedback", json={"patient_id": "typo", "instructions": "rest"})
    assert response.status_code == 404
    assert "iso-a" in client.get("/api/system/state").json()["pending_patient_ids"]


def test_follow_up_without_an_id_is_refused_when_ambiguous():
    submit("fever", "amb-a")
    submit("fever", "amb-b")
    assert client.post("/api/patient/feedback", json={"new_symptoms": "pus"}).status_code == 404


def test_confirmation_does_not_reopen_a_reviewed_case():
    submit("fever", "rev-a")
    client.post("/api/doctor/feedback", json={"patient_id": "rev-a", "instructions": "rest"})
    done = client.post("/api/patient/feedback", json={"patient_id": "rev-a", "confirmed": True}).json()
    assert done["status"] == "plan_delivered" and not done["doctor_review_required"]


def test_unrelated_question_gets_no_invented_grounding():
    answer = client.post("/api/rag/answer", json={"query": "zebra submarine tariffs"}).json()
    assert answer["sources"] == [] and "No relevant knowledge" in answer["answer"]


def test_large_and_unsupported_uploads_are_rejected():
    big = client.post("/api/rag/upload", files={"file": ("a.txt", b"x" * (5 * 1024 * 1024 + 1))})
    assert big.status_code == 413
    assert client.post("/api/rag/upload", files={"file": ("a.exe", b"x")}).status_code == 400
