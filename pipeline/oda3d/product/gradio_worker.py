"""Run one Gradio provider in isolation so the job worker can enforce a hard deadline."""

import json
import sys
from pathlib import Path

from .generators import PROVIDERS, GenInput, QuotaError


def main(name: str, cutout: str, directory: str) -> None:
    provider = next(p for p in PROVIDERS if p.timeout_s is not None and p.name == name)
    work = Path(directory)
    messages = []
    try:
        result = provider.generate(GenInput(Path(cutout), work), log=messages.append)
        payload = {"textured": result.textured, "seconds": result.seconds}
    except Exception as exc:
        payload = {"quota": isinstance(exc, QuotaError), "error": str(exc) or type(exc).__name__}
    (work / "result.json").write_text(json.dumps({**payload, "log": messages}), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
