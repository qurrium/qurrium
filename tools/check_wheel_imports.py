"""Verify that the wheel test environment imports the expected Python and Rust files."""

import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from sysconfig import get_path
from zipfile import ZipFile

import qurry


def check_wheel_imports(wheel: Path) -> None:
    """Reject source-tree imports, the Python stub, and mismatched installed files."""
    site_packages = Path(get_path("platlib")).resolve()
    with ZipFile(wheel) as archive:
        for name, module in (("qurry", qurry), ("qurry.boorust", qurry.boorust)):
            if not module.__file__:
                raise RuntimeError(f"{name} has no module file")
            path = Path(module.__file__).resolve()
            print(f"{name}.__file__ = {path}", flush=True)
            if module is qurry.boorust and not path.name.endswith(tuple(EXTENSION_SUFFIXES)):
                raise RuntimeError(f"Expected a compiled Rust extension, got {path}")
            member = path.relative_to(site_packages).as_posix()
            if archive.read(member) != path.read_bytes():
                raise RuntimeError(f"{path} does not match {wheel.name}")


if __name__ == "__main__":
    check_wheel_imports(Path(sys.argv[1]))
