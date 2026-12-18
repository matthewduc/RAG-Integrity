from pathlib import Path

from app.registry_repository import get_trusted_document
from app.registry_repository import register_document
from app.trust_registry_hash import calculate_sha256


def verify_document(
    document_id: str,
    version: str,
    file_path: str | Path,
) -> dict:
    """
    Verify document identity, version, approval, and file integrity
    against the PostgreSQL trust registry.
    """

    trusted_record = get_trusted_document(
        document_id,
        version
    )

    if trusted_record is None:
        return {
            "trusted": False,
            "reason": "Unknown document ID or version"
        }

    if trusted_record["status"] != "approved":
        return {
            "trusted": False,
            "reason": "Document is not approved"
        }

    path = Path(file_path)

    if not path.is_file():
        return {
            "trusted": False,
            "reason": "Document file not found"
        }

    actual_hash = calculate_sha256(path)

    if actual_hash != trusted_record["sha256"]:
        return {
            "trusted": False,
            "reason": "SHA-256 integrity verification failed"
        }

    return {
        "trusted": True,
        "reason": "Document identity, approval, version, and integrity verified",
        "document_id": document_id,
        "version": version,
        "sha256": actual_hash,
    }


def verify_retrieved_chunk(
    metadata: dict,
    document_text: str,
) -> dict:
    """
    Verify a retrieved ChromaDB chunk against the trusted source.
    """

    document_id = metadata.get("document_id")
    version = metadata.get("version")
    source = metadata.get("source")

    trusted_record = get_trusted_document(
        document_id,
        version
    )

    if trusted_record is None:
        return {
            "trusted": False,
            "reason": "Unknown document ID or version"
        }

    if trusted_record["status"] != "approved":
        return {
            "trusted": False,
            "reason": "Document is not approved"
        }

    if source != trusted_record["filename"]:
        return {
            "trusted": False,
            "reason": "Source filename does not match registry"
        }

    verification = verify_document(
        document_id=document_id,
        version=version,
        file_path=trusted_record["path"],
    )

    if not verification["trusted"]:
        return verification

    source_text = Path(
        trusted_record["path"]
    ).read_text(encoding="utf-8")

    if not document_text.strip():
        return {
            "trusted": False,
            "reason": "Retrieved chunk is empty"
        }

    if document_text.strip() not in source_text:
        return {
            "trusted": False,
            "reason": "Retrieved chunk does not match trusted source"
        }

    return {
        "trusted": True,
        "reason": "Source and retrieved chunk verified",
        "document_id": document_id,
        "version": version,
        "sha256": verification["sha256"],
    }