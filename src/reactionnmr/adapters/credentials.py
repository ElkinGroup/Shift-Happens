"""Optional OS credential storage; no chemical content or secrets are logged."""
from __future__ import annotations

SERVICE = 'reactionnmr-bridge'


def _keyring():
    import keyring
    # Reject plaintext/fail backends rather than silently writing a credential file.
    module = type(keyring.get_keyring()).__module__
    if not module.startswith(('keyring.backends.Windows', 'keyring.backends.macOS')):
        raise RuntimeError('Use Windows Credential Manager or macOS Keychain for provider credentials.')
    return keyring


def warm() -> None:
    """Import the credential store's library and find its backend now, on a thread of the caller's: about half a
    second, which the start screen's consultation card otherwise spent before the window first showed."""
    try:
        _keyring()
    except Exception:       # the first real read says what is wrong
        pass


def set_credential(provider: str, token: str) -> None:
    keyring = _keyring()
    try:
        keyring.set_password(SERVICE, provider.lower(), token)
    except Exception:
        raise RuntimeError('The operating-system credential store could not save the credential. Check Setup diagnostics.') from None


def get_credential(provider: str) -> str | None:
    """The stored credential, or None when there is none."""
    keyring = _keyring()
    try:
        return keyring.get_password(SERVICE, provider.lower()) or None
    except Exception:
        raise RuntimeError('The operating-system credential store could not be read. Check Setup diagnostics.') from None


def delete_credential(provider: str) -> None:
    """Remove the stored credential; nothing happens when there is none."""
    keyring = _keyring()
    try:
        if keyring.get_password(SERVICE, provider.lower()) is not None:
            keyring.delete_password(SERVICE, provider.lower())
    except Exception:
        raise RuntimeError('The operating-system credential store could not remove the credential. Check Setup diagnostics.') from None
