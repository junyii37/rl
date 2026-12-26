"""Local Qwen snapshot shared by training and tests."""

import os
from pathlib import Path


def qwen_math_path() -> str:
    """Use an explicit model directory or the pinned snapshot in the local Hub cache."""
    override = os.environ.get("QWEN_MATH_MODEL_PATH")
    if override:
        return str(Path(override).expanduser())

    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()
    return str(
        hub
        / "models--Qwen--Qwen2.5-Math-1.5B"
        / "snapshots"
        / "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
    )
