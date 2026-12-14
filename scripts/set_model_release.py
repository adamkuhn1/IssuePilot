r"""Pin a published model release as the Action's default, so users need no model inputs.

    python scripts/set_model_release.py \
        https://github.com/adamkuhn1/IssuePilot/releases/download/model-v2.0.0/issuepilot-model.tar.gz <sha256>

Commit the change: users pin the Action by commit SHA, and that commit pins the model's SHA-256.
"""
import re
import sys
from pathlib import Path

ACTION = Path(__file__).resolve().parents[1] / "action" / "action.yml"


def main(url: str, sha256: str) -> None:
    if not url.startswith("https://") or not re.fullmatch(r"[0-9a-f]{64}", sha256.lower()):
        sys.exit("usage: set_model_release.py <https url> <64-hex sha256>")
    text = ACTION.read_text()
    text = re.sub(r"(  model-url:\n(?:    .*\n)*?    default: ).*", lambda m: m.group(1) + url, text, count=1)
    text = re.sub(r"(  model-sha256:\n(?:    .*\n)*?    default: ).*", lambda m: m.group(1) + sha256.lower(), text, count=1)
    ACTION.write_text(text)
    print(f"pinned {url}\n       sha256 {sha256.lower()}\nin {ACTION}")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) == 3 else sys.exit(__doc__)
