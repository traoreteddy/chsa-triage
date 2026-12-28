"""La commande chsa-data appelle les bonnes étapes."""

import pytest

from chsa_triage.data import cli


@pytest.mark.parametrize(
    "arguments, attendu", [([], ["construire"]), (["--telecharger"], ["telecharger", "construire"])]
)
def test_cli(monkeypatch, arguments, attendu):
    appels = []
    monkeypatch.setattr("sys.argv", ["chsa-data", *arguments])
    monkeypatch.setattr(cli.sources, "telecharger", lambda: appels.append("telecharger"))
    monkeypatch.setattr(
        cli.construire, "construire", lambda ecraser: appels.append("construire") or {"manques": {}, "version": "1"}
    )
    cli.main()
    assert appels == attendu
