from pathlib import Path
import subprocess


def tiny_jpg(src: Path, max_side: int = 768, q: int = 45) -> Path:
    dst = src.with_suffix(".min.jpg")
    subprocess.run(
        [
            "sips",
            "-s", "format", "jpeg",
            "-s", "formatOptions", str(q),
            "-Z", str(max_side),
            str(src),
            "--out", str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst