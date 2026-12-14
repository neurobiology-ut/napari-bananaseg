"""Where the API key comes from, and saving it in the OS keychain (never in a plain file)."""

from __future__ import annotations

import os

SERVICE = "napari-bananaseg"
LEGACY_SERVICES = ("napari-anything-segment-banana3",)  # migrated on first load
ACCOUNT = "gemini_api_key"
ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def _keyring():
    try:
        import keyring

        return keyring
    except Exception:
        return None


def keychain_available() -> bool:
    kr = _keyring()
    if kr is None:
        return False
    try:
        from keyring.backends import fail

        return not isinstance(kr.get_keyring(), fail.Keyring)
    except Exception:
        return True


def load_api_key() -> tuple[str | None, str]:
    """Return (key, source). Source is 'keychain', an env var name, or ''."""
    kr = _keyring()
    if kr is not None:
        try:
            key = kr.get_password(SERVICE, ACCOUNT)
            if key:
                return key, "keychain"
            for old in LEGACY_SERVICES:
                key = kr.get_password(old, ACCOUNT)
                if key:
                    kr.set_password(SERVICE, ACCOUNT, key)
                    try:
                        kr.delete_password(old, ACCOUNT)
                    except Exception:
                        pass
                    return key, "keychain"
        except Exception:
            pass
    for var in ENV_VARS:
        if os.environ.get(var):
            return os.environ[var], f"${var}"
    return None, ""


def save_api_key(key: str) -> None:
    kr = _keyring()
    if kr is None:
        raise RuntimeError("keyring is not installed")
    kr.set_password(SERVICE, ACCOUNT, key)


def delete_api_key() -> None:
    kr = _keyring()
    if kr is None:
        return
    try:
        kr.delete_password(SERVICE, ACCOUNT)
    except Exception:
        pass
