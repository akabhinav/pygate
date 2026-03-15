"""Key hashing (SHA-256) and encryption helpers."""

from __future__ import annotations

import hashlib
import os
import secrets

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def hash_key(raw_key: str) -> str:
    """SHA-256 hash of raw API key."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


def generate_api_key(prefix: str = "sk-") -> str:
    """Generate a cryptographically random API key with prefix."""
    random_part = secrets.token_urlsafe(30)
    return f"{prefix}{random_part}"


def encrypt_value(plaintext: str, salt_key: str) -> str:
    """AES-256-GCM encryption of a plaintext value."""
    key = hashlib.sha256(salt_key.encode()).digest()
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)
    ciphertext = aesgcm.encrypt(nonce, plaintext.encode(), None)
    import base64
    return base64.b64encode(nonce + ciphertext).decode()


def decrypt_value(encrypted: str, salt_key: str) -> str:
    """Decrypt an AES-256-GCM encrypted value."""
    import base64
    key = hashlib.sha256(salt_key.encode()).digest()
    raw = base64.b64decode(encrypted)
    nonce = raw[:12]
    ciphertext = raw[12:]
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ciphertext, None).decode()
