import re

def sanitize_filename(filename: str) -> str:
    # Remove path traversal and non-safe characters
    filename = filename.strip().replace("..", "")
    filename = re.sub(r"[^a-zA-Z0-9_\-.]", "_", filename)
    return filename
