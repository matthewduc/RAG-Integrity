from app.database import get_connection


def get_trusted_document(
    document_id: str,
    version: str
) -> dict | None:
    """
    Retrieve a document's trust record from PostgreSQL.
    """

    query = """
        SELECT
            document_id,
            version,
            status,
            sha256,
            filename,
            source_path,
            effective_date
        FROM trusted_documents
        WHERE document_id = %s
          AND version = %s
    """

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                query,
                (document_id, version)
            )

            row = cursor.fetchone()

    if row is None:
        return None

    return {
        "document_id": row[0],
        "version": row[1],
        "status": row[2],
        "sha256": row[3].strip(),
        "filename": row[4],
        "path": row[5],
        "effective_date": row[6],
    }


def register_document(
    document_id: str,
    version: str,
    status: str,
    sha256: str,
    filename: str,
    source_path: str,
    effective_date=None,
):
    """
    Register a document version in PostgreSQL.
    """

    query = """
        INSERT INTO trusted_documents (
            document_id,
            version,
            status,
            sha256,
            filename,
            source_path,
            effective_date
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    """

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                query,
                (
                    document_id,
                    version,
                    status,
                    sha256,
                    filename,
                    source_path,
                    effective_date,
                )
            )