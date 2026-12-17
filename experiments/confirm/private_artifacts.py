"""Guard for tests that need private research artifacts which are not in the public repository.

Some confirmatory-pipeline tests compare against stored held-out runs, frozen records, detector logits and the
detector checkpoint. Those files are kept private until the project is final, so a public clone cannot run them.

Rule (decided per test module, from paths relative to the repository root):
  * none of the listed private paths exists, and AI360_REQUIRE_PRIVATE_ARTIFACTS is not "1"
      -> public clone: the tests are skipped, with the missing paths in the skip reason;
  * some but not all of them exist
      -> a private environment with missing files: FileNotFoundError (never a skip);
  * AI360_REQUIRE_PRIVATE_ARTIFACTS=1 and any of them is missing
      -> FileNotFoundError (use this in the private validation environment).
Nothing here changes what the tests assert.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = "AI360_REQUIRE_PRIVATE_ARTIFACTS"


class Status:
    def __init__(self, paths, what):
        self.paths = list(paths)
        self.missing = [p for p in self.paths if not (ROOT / p).exists()]
        required = os.environ.get(ENV, "") == "1"
        if self.missing and (required or len(self.missing) < len(self.paths)):
            why = f"{ENV}=1 is set" if required else "other private artifacts are present"
            raise FileNotFoundError(f"{what}: private artifacts missing ({why}): {', '.join(self.missing)}")
        self.skip = bool(self.missing)
        self.reason = (f"{what} needs private artifacts that are not in the public repository "
                       f"(missing: {', '.join(self.missing)}). In the private validation environment set {ENV}=1 "
                       f"so that missing files fail instead of skipping.")


def check(paths, what):
    """Return a Status; raise FileNotFoundError for a private environment with missing files."""
    return Status(paths, what)


def skip_module_if_public(paths, what):
    """Module-level guard for test modules that load private files at import time."""
    status = check(paths, what)
    if not status.skip:
        return
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(status.reason, allow_module_level=True)
    raise SystemExit("SKIPPED: " + status.reason)
