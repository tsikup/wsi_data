"""Run from outside the checkout with the installed wheel's Python 3.11."""

import hashlib
import json
import subprocess
import sys
import sysconfig
import tomllib
from email import message_from_bytes
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile


def check_wheel(checkout, wheel):
    import wsi_data

    assert sys.version_info[:2] == (3, 11) and sys.prefix != sys.base_prefix
    assert not Path.cwd().is_relative_to(checkout), Path.cwd()
    installed = distribution("wsi_data")
    origin = Path(wsi_data.__file__).resolve()
    assert origin == Path(str(installed.locate_file("wsi_data/__init__.py"))).resolve(), origin
    assert origin.is_relative_to(Path(sysconfig.get_path("purelib")).resolve()), origin
    direct_url = json.loads(installed.read_text("direct_url.json") or "{}")
    assert direct_url["url"] == wheel.as_uri(), direct_url
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert direct_url["archive_info"]["hashes"]["sha256"] == digest, direct_url

    tracked = subprocess.check_output(
        ["git", "-C", str(checkout), "ls-files", "src/wsi_data"], text=True
    ).splitlines()
    with ZipFile(wheel) as archive:
        files = sorted(name for name in archive.namelist() if name.startswith("wsi_data/"))
        assert files == sorted(t.removeprefix("src/") for t in tracked), files
        for name in files:
            assert archive.read(name) == (checkout / "src" / name).read_bytes(), name
        metadata_path, = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = message_from_bytes(archive.read(metadata_path))
        assert metadata["Requires-Python"] == installed.metadata["Requires-Python"] == ">=3.11"
        assert metadata.get_all("Provides-Extra") == ["openslide-bin"]
        native = [r for r in metadata.get_all("Requires-Dist") if r.startswith("openslide-bin")]
        assert native == ['openslide-bin; extra == "openslide-bin"'], native
    print(f"Wheel: {len(files)} tracked package files matched; Requires-Python: >=3.11")
    print(f"Installed {installed.version}: {origin}; wheel SHA256: {digest}")

    project = tomllib.loads((checkout / "pyproject.toml").read_text())["project"]
    for requirement in project["dependencies"]:
        if " @ git+" not in requirement:
            continue
        name, url = requirement.split(" @ git+", 1)
        remote, revision = url.rsplit("@", 1)
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        dependency = distribution(name)
        source = json.loads(dependency.read_text("direct_url.json") or "{}")
        assert source["url"] == remote and source["vcs_info"]["commit_id"] == revision, source
        print(f"Git revision: {name} {dependency.version} {revision}")


def check_native():
    import openslide
    import openslide_bin

    # Verify a call into the native library and its provenance, without slide I/O.
    library = Path(openslide.lowlevel._lib._name).resolve()
    assert library.is_relative_to(Path(openslide_bin.__file__).resolve().parent), library
    assert openslide.lowlevel.get_version() == openslide.__library_version__ == "4.0.1"
    print(f"OpenSlide Python {openslide.__version__}; native {openslide.__library_version__}: {library}")


if __name__ == "__main__":
    if sys.argv[1:] == ["native"]:
        check_native()
    else:
        check_wheel(*(Path(value).resolve(strict=True) for value in sys.argv[1:]))
