"""API-key storage backed by the system keyring."""

from __future__ import annotations

import contextlib

import keyring

SERVICE = "rdkitai"


def set_key(provider: str, key: str) -> None:
    keyring.set_password(SERVICE, provider, key)


def get_key(provider: str) -> str | None:
    return keyring.get_password(SERVICE, provider)


def delete_key(provider: str) -> None:
    with contextlib.suppress(keyring.errors.PasswordDeleteError):
        keyring.delete_password(SERVICE, provider)


def has_key(provider: str) -> bool:
    return get_key(provider) is not None
