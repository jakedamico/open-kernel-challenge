"""Accept the challenge's rules and terms, as a person, over the HTTP API.

The official path is `okc login`: it shows the rules, asks, mints a token through GitHub's
device flow and posts the acceptance. On Oct 29 2026 the device-flow route failed most of the
time (HTTP 502), so the token was minted by hand (CLAUDE.md, Sign-in) and the acceptance never
went out. This script does only that last step: it shows the same links, asks the same two
questions, and posts POST /rules/accept at the current version with the token from .env.

It refuses to run without a terminal: a person accepts the rules; an agent doesn't, for anyone.

    python tools/accept_rules.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from harness import api  # noqa: E402


def ask(question: str) -> bool:
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


def main() -> int:
    if not sys.stdin.isatty():
        print("accept_rules.py needs a terminal: a person accepts the rules, an agent doesn't")
        return 2
    if not api.token():
        print("OKC_TOKEN is not set: put the token in .env first")
        return 2
    rules = api.request("GET", "/rules")
    me = api.request("GET", "/me", auth=True)
    print("signed in as:", json.dumps({k: v for k, v in me.items() if k != "rules"}))
    current = me.get("rules") or {}
    if current.get("accepted_at") and current.get("version") == rules["version"]:
        print(f"rules version {rules['version']} already accepted at {current['accepted_at']}")
        return 0
    print()
    print("Participation is governed by the Paradigm Muse Spark Open Kernel Challenge Official")
    print("Rules and Paradigm Terms of Use:")
    print("  Official Rules  ", rules["terms"])
    print("  Rules page      ", rules["rules"])
    print("  Terms of Use     https://www.paradigm.xyz/terms")
    print("The Paradigm Privacy Policy applies to your information:")
    print("  Privacy Policy   https://www.paradigm.xyz/privacy")
    print("  rules version:  ", rules["version"])
    print()
    if not ask("Do you agree to the Challenge Rules, Paradigm Terms, and Paradigm Privacy Policy?"):
        print("not accepted; nothing sent")
        return 1
    meta_email = ask("May your email address be shared with Meta?")
    out = api.request(
        "POST", "/rules/accept", {"version": rules["version"], "meta_email": meta_email}, auth=True
    )
    print("accept:", json.dumps(out))
    me = api.request("GET", "/me", auth=True)
    print("me.rules:", json.dumps(me.get("rules")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
