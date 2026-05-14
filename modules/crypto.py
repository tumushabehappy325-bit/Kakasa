"""
crypto.py
SecureSeal - Fernet symmetric encryption utility for metadata
"""

import os
import json
import base64
from cryptography.fernet import Fernet, InvalidToken


# ======================
# Key management
# ======================

_KEY_FILE = os.path.join(os.path.dirname(__file__), ".seal_key")


def _load_or_create_key() -> bytes:
    """
    Load existing encryption key or create a new one.
    Key is stored locally for consistent encryption/decryption.
    """
    if os.path.exists(_KEY_FILE):
        with open(_KEY_FILE, "rb") as f:
            return f.read()

    key = Fernet.generate_key()

    with open(_KEY_FILE, "wb") as f:
        f.write(key)

    return key


def _get_cipher() -> Fernet:
    """Return initialized Fernet cipher."""
    return Fernet(_load_or_create_key())


# ======================
# Core encryption logic
# ======================

def encrypt(data: dict | str) -> str:
    """
    Encrypt metadata (dict or JSON string) and return base64 string.
    Safe for embedding in steganography or storage.
    """
    if isinstance(data, dict):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    else:
        payload = str(data).encode("utf-8")

    encrypted = _get_cipher().encrypt(payload)
    return base64.b64encode(encrypted).decode("utf-8")


def decrypt(token: str) -> dict | str:
    """
    Decrypt base64-encoded token.
    Returns dict if JSON, otherwise raw string.
    """
    try:
        raw = base64.b64decode(token.encode("utf-8"))
        decrypted = _get_cipher().decrypt(raw).decode("utf-8")

        # Try JSON parsing (metadata case)
        try:
            return json.loads(decrypted)
        except json.JSONDecodeError:
            return decrypted

    except InvalidToken:
        raise ValueError("Invalid or corrupted encrypted data")


# ======================
# Backward compatibility (optional)
# ======================

def encrypt_data(data: dict | str) -> str:
    """Alias for older app versions."""
    return encrypt(data)


def decrypt_data(token: str) -> dict | str:
    """Alias for older app versions."""
    return decrypt(token)