"""Download immutable Granite inputs without credentials or a Hub cache."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import time


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file contents in {path}")


def download(path, url, expected):
    import requests

    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for delay in (0, 5, 20, 60, 120):
        time.sleep(delay)
        print(f"Downloading {path}", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            pending = Path(temp) / path.name
            try:
                with requests.get(url, timeout=(30, 180), stream=True) as response:
                    response.raise_for_status()
                    with pending.open("wb") as stream:
                        for block in response.iter_content(1024 * 1024):
                            stream.write(block)
                verify(pending, expected)
                pending.replace(path)
                return
            except (requests.RequestException, ValueError) as error:
                if delay == 120:
                    raise
                print(f"Retrying {path} after {type(error).__name__}", flush=True)


def fetch(manifest, weights):
    prefix = "https://huggingface.co/{model}/resolve/{revision}/".format(**manifest)
    files = [(weights / name, prefix + name, digest) for name, digest in manifest["files"].items()]
    for group in ("dump", "external"):
        for spec in manifest[group].values():
            files.append((Path("/data/external") / spec["file"], spec["url"], spec["sha256"]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download, *item) for item in files]
        for job in jobs:
            job.result()
