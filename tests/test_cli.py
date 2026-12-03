"""Unified ``odet`` CLI smoke tests."""

from __future__ import annotations

import re

import pytest


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_odet_version(capsys, monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    import oriented_det.cli as odet_cli

    monkeypatch.setattr(odet_cli, "_package_version", lambda _name: "0.4.4")
    odet_cli.main([flag])
    out = capsys.readouterr().out.strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", out)
