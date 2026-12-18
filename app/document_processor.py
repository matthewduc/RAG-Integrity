
import re


def split_policy_into_chunks(text: str) -> list[str]:
    """
    Split a policy document into chunks based on SECTION headings.

    Each chunk retains its original section heading.
    """

    pattern = r"(?=SECTION \d+:)"

    sections = re.split(pattern, text)

    chunks = []

    for section in sections:
        section = section.strip()

        # Ignore document header and empty sections.
        if not section.startswith("SECTION "):
            continue

        # Remove the final policy marker if present.
        section = re.sub(
            r"\n*END OF POLICY\s*$",
            "",
            section
        ).strip()

        if section:
            chunks.append(section)

    return chunks

