"""Check GitHub access without exposing or persisting credentials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com/repos/Lucien-Nova/AgriMOE"


def git_credential(operation: str, payload: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="/bin/false")
    return subprocess.run(
        ["git", "-C", str(ROOT), "credential", operation],
        input=payload, text=True, capture_output=True, env=env, timeout=15,
    )


def obtain_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token
    result = git_credential("fill", "protocol=https\nhost=github.com\n\n")
    if result.returncode:
        return None
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    return values.get("password") or None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the Authorization header to another host.
        return None


def check_access(token: str) -> dict:
    request = urllib.request.Request(API, headers={
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github+json",
    })
    with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
        return json.load(response)


def cache_token(token: str, hours: int) -> bool:
    if any(char in token for char in "\r\n\0"):
        raise ValueError("Invalid credential format")
    # Invoke only the in-memory helper; never an existing plaintext store helper.
    result = subprocess.run(
        ["git", "credential-cache", f"--timeout={hours * 3600}", "store"],
        input=f"protocol=https\nhost=github.com\nusername=x-access-token\npassword={token}\n\n",
        text=True, capture_output=True, timeout=15,
    )
    return result.returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-env-token", action="store_true")
    parser.add_argument("--cache-hours", type=int, choices=range(1, 721), default=720,
                        metavar="1..720")
    args = parser.parse_args(argv)
    try:
        if args.cache_env_token and not (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")):
            print("MISSING_ENV_TOKEN: set GITHUB_TOKEN or GH_TOKEN locally; never paste it in chat.")
            return 2
        token = obtain_token()
        if not token:
            print("NO_CREDENTIAL: memory cache is empty and no token environment variable is set.")
            return 2
        data = check_access(token)
        if not data.get("permissions", {}).get("push", False):
            print("READ_ONLY: repository is accessible, but Contents write access is not confirmed.")
            return 3
        if args.cache_env_token:
            if not cache_token(token, args.cache_hours):
                print("CACHE_FAILED: credential helper failed; no credential details were logged.")
                return 4
            print(f"CACHE_OK: in-memory cache lifetime is {args.cache_hours} hours.")
        print("REPOSITORY_WRITE_OK: Contents write confirmed; Actions/PR/Workflow scopes not checked.")
        return 0
    except urllib.error.HTTPError as exc:
        print(f"GITHUB_HTTP_{exc.code}: check token validity, repository access and permissions.")
    except (OSError, ValueError, subprocess.SubprocessError):
        print("ACCESS_CHECK_FAILED: network/helper/response error; credential details suppressed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
