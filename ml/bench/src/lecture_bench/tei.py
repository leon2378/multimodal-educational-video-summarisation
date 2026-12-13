"""Resolve the pinned TEI build for Compose and the isolated benchmark server."""

import os
import subprocess

# The image name prefixes from TEI v1.9.4's .github/workflows/matrix.json.
_PREFIX = {
    "7.5": "turing-",
    "8.0": "",
    "8.6": "86-",
    "8.9": "89-",
    "9.0": "hopper-",
    "10.0": "100-",
    "12.0": "120-",
    "12.1": "121-",
}


def image_tag(capability: str) -> str:
    """Use the multi-architecture CUDA image if the device cannot be identified."""
    return _PREFIX.get(capability.strip(), "cuda-") + "1.9.4"


def gpu_tag() -> str:
    if override := os.environ.get("TEI_GPU_TAG"):
        return override
    try:
        devices = subprocess.run(  # noqa: S603 - fixed arguments without a shell
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return image_tag("")
    return image_tag(devices.stdout.partition("\n")[0])


if __name__ == "__main__":
    print(gpu_tag())
