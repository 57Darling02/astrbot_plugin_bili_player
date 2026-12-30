from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys

import pytest


PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.accounts import (
    AccountCredentials,
    AccountProfile,
    CredentialStore,
    CredentialStoreError,
)


RECORD = AccountCredentials(
    cookies={"SESSDATA": "test-cookie"},
    profile=AccountProfile(display_name="管理员"),
    saved_at=1234.5,
)
PAYLOAD = (
    '{"version":1,"bilibili":{"cookies":{"SESSDATA":"test-cookie"},'
    '"profile":{"display_name":"管理员"},"saved_at":1234.5}}'
).encode("utf-8")
EMPTY_PAYLOAD = b'{"version":1}'


def test_save_without_fchmod_persists_and_clears_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "fchmod", raising=False)
    path = tmp_path / "data" / "accounts.json"
    store = CredentialStore(path)

    async def save_and_reload() -> None:
        await store.save(RECORD)
        assert path.read_bytes() == PAYLOAD
        assert await store.load() == RECORD
        assert list(path.parent.iterdir()) == [path]

        await store.save(None)
        assert path.read_bytes() == EMPTY_PAYLOAD
        assert await store.load() is None
        assert list(path.parent.iterdir()) == [path]

    asyncio.run(save_and_reload())


def test_save_with_fchmod_restricts_open_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modes: list[int] = []

    def fchmod(descriptor: int, mode: int) -> None:
        assert os.fstat(descriptor).st_size == 0
        modes.append(mode)

    monkeypatch.setattr(os, "fchmod", fchmod, raising=False)
    path = tmp_path / "accounts.json"
    path.write_bytes(EMPTY_PAYLOAD)
    store = CredentialStore(path)

    asyncio.run(store.save(RECORD))

    assert modes == [0o600]
    assert path.read_bytes() == PAYLOAD
    assert asyncio.run(store.load()) == RECORD
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("failure_stage", ["fchmod", "replace", "chmod"])
def test_save_wraps_oserror_and_cleans_up_without_removing_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    path = tmp_path / "accounts.json"
    path.write_bytes(EMPTY_PAYLOAD)
    store = CredentialStore(path)
    error = OSError("simulated filesystem failure")
    descriptors: list[int] = []
    modes: list[int] = []

    def fchmod(descriptor: int, mode: int) -> None:
        descriptors.append(descriptor)
        modes.append(mode)
        if failure_stage == "fchmod":
            raise error

    def fail(*args: object) -> None:
        raise error

    monkeypatch.setattr(os, "fchmod", fchmod, raising=False)
    if failure_stage != "fchmod":
        monkeypatch.setattr(os, failure_stage, fail)

    with pytest.raises(CredentialStoreError, match="^账号凭证文件无法保存$") as caught:
        asyncio.run(store.save(RECORD))

    assert caught.value.__cause__ is error
    assert modes == [0o600]
    assert path.read_bytes() == (PAYLOAD if failure_stage == "chmod" else EMPTY_PAYLOAD)
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
