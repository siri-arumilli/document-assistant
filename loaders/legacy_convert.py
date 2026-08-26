from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from loaders.base_loader import LoaderError

logger = logging.getLogger(__name__)

SOFFICE_TIMEOUT_SECONDS = 60


def convert_to_modern_format(filename: str, file_bytes: bytes, target_ext: str) -> bytes:
    """Convert a legacy .doc/.ppt file to .docx/.pptx via headless LibreOffice."""
    if shutil.which("soffice") is None:
        raise LoaderError("LibreOffice ('soffice') is not installed, so legacy files can't be converted.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_path = tmp_path / filename
        src_path.write_bytes(file_bytes)

        try:
            subprocess.run(
                [
                    "soffice",
                    "--headless",
                    "--convert-to", target_ext.lstrip("."),
                    "--outdir", str(tmp_path),
                    str(src_path),
                ],
                check=True,
                capture_output=True,
                timeout=SOFFICE_TIMEOUT_SECONDS,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.warning("LibreOffice conversion failed for '%s': %s", filename, e)
            raise LoaderError(f"LibreOffice failed to convert legacy file '{filename}': {e}") from e

        converted_path = src_path.with_suffix(f".{target_ext.lstrip('.')}")
        if not converted_path.exists():
            raise LoaderError(
                f"LibreOffice conversion of '{filename}' did not produce an output file (file may be corrupt)."
            )

        return converted_path.read_bytes()
