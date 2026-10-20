from types import SimpleNamespace
import urllib.error

import pytest

from scripts import check_github_access as module


@pytest.fixture(autouse=True)
def no_tokens(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)


def test_empty_cache_is_noninteractive(monkeypatch, capsys):
    monkeypatch.setattr(module, "git_credential", lambda *args: SimpleNamespace(returncode=128))
    assert module.main([]) == 2
    assert "NO_CREDENTIAL" in capsys.readouterr().out


def test_env_avoids_helper(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-secret-not-real")
    assert module.obtain_token() == "test-secret-not-real"


def test_cache_parser(monkeypatch):
    monkeypatch.setattr(module, "git_credential", lambda *args: SimpleNamespace(
        returncode=0, stdout="username=test\npassword=example=a\n"))
    assert module.obtain_token() == "example=a"


@pytest.mark.parametrize("code", [401, 403, 404])
def test_http_errors_never_print_details(monkeypatch, capsys, code):
    secret = "test-secret-not-real"
    monkeypatch.setenv("GITHUB_TOKEN", secret)

    def fail(token):
        raise urllib.error.HTTPError(module.API, code, secret, {}, None)

    monkeypatch.setattr(module, "check_access", fail)
    assert module.main([]) == 1
    output = capsys.readouterr().out
    assert secret not in output
    assert str(code) in output


def test_write_access_and_opt_in_cache(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "example")
    monkeypatch.setattr(module, "check_access", lambda _: {"permissions": {"push": True}})
    calls = []
    monkeypatch.setattr(module, "cache_token", lambda token, hours: calls.append(hours) or True)
    assert module.main([]) == 0
    assert calls == []
    assert module.main(["--cache-env-token", "--cache-hours", "24"]) == 0
    assert calls == [24]
    assert "example" not in capsys.readouterr().out


def test_read_only_does_not_cache(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "example")
    monkeypatch.setattr(module, "check_access", lambda _: {"permissions": {"push": False}})
    assert module.main(["--cache-env-token"]) == 3


def test_missing_env_cannot_cache(monkeypatch):
    assert module.main(["--cache-env-token"]) == 2


def test_helper_errors_are_redacted(monkeypatch, capsys):
    def fail():
        raise OSError("example-secret")
    monkeypatch.setattr(module, "obtain_token", fail)
    assert module.main([]) == 1
    assert "example-secret" not in capsys.readouterr().out


def test_cache_uses_only_memory_helper(monkeypatch):
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, **kwargs:
                        calls.append((cmd, kwargs)) or SimpleNamespace(returncode=0))
    assert module.cache_token("example", 24)
    assert calls[0][0] == ["git", "credential-cache", "--timeout=86400", "store"]
    assert calls[0][1]["capture_output"] is True


def test_cache_rejects_line_injection():
    with pytest.raises(ValueError):
        module.cache_token("example\nurl=https://other.invalid", 8)


def test_redirect_refused():
    assert module.NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.invalid") is None


def test_thirty_day_cache_default(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "example")
    monkeypatch.setattr(module, "check_access", lambda _: {"permissions": {"push": True}})
    calls = []
    monkeypatch.setattr(module, "cache_token", lambda token, hours: calls.append(hours) or True)
    assert module.main(["--cache-env-token"]) == 0
    assert calls == [720]


def test_explicit_thirty_day_cache(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "example")
    monkeypatch.setattr(module, "check_access", lambda _: {"permissions": {"push": True}})
    monkeypatch.setattr(module, "cache_token", lambda token, hours: hours == 720)
    assert module.main(["--cache-env-token", "--cache-hours", "720"]) == 0
