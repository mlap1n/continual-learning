"""Download the pinned inputs for training and benchmark preparation."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from .run30 import CODE, MANIFEST, checked, read, sha


@contextmanager
def snapshot(path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            yield stream
            stream.close()
            if expected is not None:
                checked(pending, expected)
            pending.replace(path)
        finally:
            stream.close()
            pending.unlink(missing_ok=True)


@contextmanager
def response(url):
    for delay in (0, 5, 15, 30, 60, 120, 180):
        sleep(delay)
        try:
            source = urlopen(url, timeout=60)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or delay == 180:
                raise
        except (URLError, TimeoutError):
            if delay == 180:
                raise
        else:
            break
    with source:
        yield source


def available(path, expected):
    return path.is_file() and sha(path) == expected


def download(path, url, expected):
    if available(path, expected):
        return
    print(f"Downloading {path}", flush=True)
    with response(url) as source, snapshot(path, expected) as target:
        copyfileobj(source, target, length=1024 * 1024)


def prepare_model_config(path, url, source_digest, expected):
    if available(path, expected):
        return
    with response(url) as source:
        contents = source.read()
    if sha256(contents).hexdigest() != source_digest:
        raise ValueError(f"Unexpected digest for {url}")
    config = json.loads(contents)
    for key in ("attn_pdrop", "embd_pdrop", "resid_pdrop"):
        config[key] = 0.0
    with snapshot(path, expected) as target:
        target.write((json.dumps(config, indent=2, sort_keys=True) + "\n").encode())


def download_rows(name, spec, path, cache):
    if available(path, spec["sha256"]):
        return
    print(f"Downloading {name} benchmark documents", flush=True)
    with snapshot(path, spec["sha256"]) as target:
        for offset in spec["offsets"]:
            page = cache / f"{name}-{offset}.json"
            query = urlencode({
                "dataset": spec["repo"], "config": spec["config"], "split": spec["split"],
                "offset": offset, "length": spec["batch"],
            })
            cached = page.is_file()
            if cached:
                contents = page.read_bytes()
            else:
                sleep(4.2)
                with response(f"https://datasets-server.huggingface.co/rows?{query}") as source:
                    contents = source.read()
            rows = json.loads(contents)["rows"]
            if [row["row_idx"] for row in rows] != list(range(offset, offset + spec["batch"])):
                raise ValueError(f"{name}: unexpected row indices at offset {offset}")
            if any(row["truncated_cells"] for row in rows):
                raise ValueError(f"{name}: truncated source rows at offset {offset}")
            if not cached:
                with snapshot(page) as target_page:
                    target_page.write(contents)
            for record in rows:
                row = record["row"]
                ident = str(record["row_idx"])
                group = row["repo_name"] if name == "code" else ident
                entry = {"id": ident, "text": row[spec["field"]], "group": group}
                target.write(json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n")


def stream_files(out):
    recipe = read(CODE.parents[1] / "recipes/gpt2-continual-v1.json")
    for name, digest in read(CODE / "sources.json")["streams"].items():
        item = recipe["sources"][name]
        extension = ".gz" if item["format"] == "json" else ".parquet"
        url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}".format(**item)
        yield out / "streams" / (name + extension), url, digest


def fetch(out, models):
    benchmark = read(MANIFEST)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download, *item) for item in stream_files(out)]
        jobs.append(pool.submit(fetch_models, out / "models", models))
        for item in benchmark["external_sources"].values():
            jobs.append(pool.submit(download, out / "external" / item["file"], item["url"], item["sha256"]))
        # Serialize requests to the rate-limited rows endpoint.
        for name, item in benchmark["input_sources"].items():
            if "offsets" in item:
                download_rows(name, item, out / "benchmark-input" / f"{name}.jsonl", out / "source-pages")
            else:
                download(out / "benchmark-input" / item["file"], item["url"], item["sha256"])
        for job in jobs:
            job.result()


def fetch_models(out, models):
    profiles = read(CODE / "sources.json")["models"]
    for size in models:
        model = f"gpt2-{size}"
        profile = profiles[size]
        destination = out / model
        revision = profile["revision"]
        for name, expected in profile["files"].items():
            url = f"https://huggingface.co/openai-community/{model}/resolve/{revision}/{quote(name)}"
            if name == "config.json" and "dropout_disabled_config_sha256" in profile:
                prepare_model_config(destination / name, url, expected, profile["dropout_disabled_config_sha256"])
            else:
                download(destination / name, url, expected)
        (destination / "huggingface-revision.txt").write_text(revision + "\n", encoding="utf-8")
