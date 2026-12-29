"""Build the public web page: the local UI plus Python, as plain static files.

    uv run python tools/build_site.py --out site
    python -m http.server --directory site 8000

The page a visitor gets is the one ``cmtool ui`` serves, with one word changed in its
head so that it calls the toolkit inside the browser (Pyodide) instead of over HTTP.
Nothing is translated: ``engine/app.zip`` holds the same ``cmtool`` sources the tests
run against, so the page cannot drift from the toolkit.

Everything is served from the site itself. The three third-party files are fetched
once from the npm and PyPI registries, pinned by version and checked by SHA-256.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "cmtool"

PYODIDE = (
    "https://registry.npmjs.org/pyodide/-/pyodide-314.0.8.tgz",
    "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb",
)
#: The wasm build of numpy matching that Pyodide (CPython 3.14, ABI 2026_0). PyPI
#: carries these from numpy 2.6 on, and 2.6.0rc1 is the first.
NUMPY = (
    "https://files.pythonhosted.org/packages/17/b2/"
    "61f2d05541958d904dd53fc991ad5f40211958b96a78fd79ecc5f3b18d3f/"
    "numpy-2.6.0rc1-cp314-cp314-pyemscripten_2026_0_wasm32.whl",
    "e716de8a724cf127b8a0accf200d13cc1f985021dfa99894085ea60c16755da8",
)

#: What Pyodide needs at run time; the rest of the npm package is for developers.
RUNTIME = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
)

#: Parts of the toolkit the page never imports. They need cadquery, OpenCV,
#: matplotlib, FastAPI or a terminal.
LEFT_OUT = ("cad/", "vision/", "dataset/", "schema/", "cli.py", "ui/app.py", "ui/server.py")


def fetch(url: str, sha256: str, cache: Path) -> bytes:
    """Return a pinned file, from the cache when it is there and intact."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[1]
    if not path.is_file():
        print(f"fetching {url}")
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        path.unlink()
        raise SystemExit(f"{path.name}: expected sha256 {sha256}, got {found}")
    return data


def slim_numpy(wheel: bytes) -> bytes:
    """Drop numpy's own tests, type stubs and Fortran tools: a third of the download."""
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(wheel)) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as target,
    ):
        for item in source.infolist():
            name = item.filename
            if (
                "/tests/" in name
                or name.endswith((".pyi", ".a", ".h", ".pxd", ".pyx", ".md"))
                or name.startswith(("numpy/f2py/", "numpy/distutils/"))
            ):
                continue
            target.writestr(_entry(name), source.read(item))
    return out.getvalue()


def _entry(name: str) -> zipfile.ZipInfo:
    """Return a zip entry with a fixed date, so equal inputs give an equal file."""
    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def app_zip() -> bytes:
    """Zip cmtool, its configs, the example designs and PyYAML's pure-Python half."""
    import yaml

    files: dict[str, bytes] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if not name.startswith(LEFT_OUT):
            files[f"cmtool/{name}"] = path.read_bytes()
    for kind, folder in (("configs", ROOT / "configs"), ("designs", ROOT / "examples/designs")):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.stem.endswith("_report"):
                name = path.relative_to(folder).as_posix()
                files[f"cmtool/_data/{kind}/{name}"] = path.read_bytes()
    for path in sorted(Path(yaml.__file__).parent.glob("*.py")):
        files[f"yaml/{path.name}"] = path.read_bytes()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in files.items():
            archive.writestr(_entry(name), data)
    return out.getvalue()


def opening_example() -> dict[str, object]:
    """Solve the first example now, so the page has something true to show at once."""
    from cmtool.ui.bridge import call

    def ask(name: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        reply = json.loads(call(name, json.dumps(payload or {})))
        if not reply["ok"]:
            raise SystemExit(f"{name}: {reply['error']}")
        return dict(reply["result"])

    meta = ask("meta")
    name = meta["presets"][0]["id"]  # type: ignore[index]
    params = ask("preset", {"name": name})
    return {
        "meta": meta,
        "name": name,
        "params": params,
        "solved": ask("solve", params),
        "flexures": ask("flexures", params),
    }


def rounded(value: object) -> object:
    """Seven significant digits are plenty to draw with, and halve the file."""
    if isinstance(value, float):
        return float(f"{value:.7g}")
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def commit() -> str:
    """Return the commit this site is built from."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def build(out: Path, cache: Path) -> None:
    """Write the whole site to ``out``, replacing what is there."""
    if out.exists():
        shutil.rmtree(out)
    engine = out / "engine"
    engine.mkdir(parents=True)

    ui, viz = PACKAGE / "ui" / "static", PACKAGE / "viz" / "static"
    shutil.copytree(ui, out / "static", ignore=shutil.ignore_patterns("index.html"))
    shutil.copytree(viz, out / "shared")
    page = (ui / "index.html").read_text(encoding="utf-8")
    local, browser = 'name="cmtool-mode" content="local"', 'name="cmtool-mode" content="browser"'
    if page.count(local) != 1:
        raise SystemExit("index.html no longer has its cmtool-mode tag")
    (out / "index.html").write_text(page.replace(local, browser), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")

    with tarfile.open(fileobj=io.BytesIO(fetch(*PYODIDE, cache)), mode="r:gz") as archive:
        for name in RUNTIME:
            member = archive.extractfile(f"package/{name}")
            if member is None:
                raise SystemExit(f"{name} is missing from the Pyodide package")
            data = member.read()
            (engine / name).write_bytes(data)
            if name.endswith(".wasm"):  # unpacked by worker.js
                (engine / f"{name}.gz").write_bytes(gzip.compress(data, 9, mtime=0))
    pieces = {"numpy.zip": slim_numpy(fetch(*NUMPY, cache)), "app.zip": app_zip()}
    for name, data in pieces.items():
        (engine / name).write_bytes(data)

    stamp = commit()
    manifest = {
        "numpy": "numpy.zip?" + hashlib.sha256(pieces["numpy.zip"]).hexdigest()[:12],
        "app": "app.zip?" + hashlib.sha256(pieces["app.zip"]).hexdigest()[:12],
        "commit": stamp,
    }
    (engine / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    first = json.dumps(rounded(opening_example()), separators=(",", ":"))
    (out / "static" / "first.json").write_text(first, encoding="utf-8")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} from {stamp[:10]}: {total / 1e6:.1f} MB before compression")


def main() -> None:
    """Parse arguments and build."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "site")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    build(args.out.resolve(), args.cache.resolve())


if __name__ == "__main__":
    main()
