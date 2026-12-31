"""Reconstruct selected first revisions with the pinned MediaWiki parser."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import time
from zipfile import ZipFile

PARSER = (
    "https://files.pythonhosted.org/packages/79/38/1e058c40d19caa2f0bc5474cf285ad78f6a0e72ef6262a8471534d308091/"
    "mwparserfromhell-0.7.2-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl"
)
PIN = "1c992003d7a053963006c94ce7eeaf509575c02bf132181da8130086c18ad5df"


def install_parser():
    import requests

    response = requests.get(PARSER, timeout=90)
    response.raise_for_status()
    if sha256(response.content).hexdigest() != PIN:
        raise ValueError("Unexpected MediaWiki parser wheel")
    directory = Path("/tmp/wiki-parser")
    with ZipFile(BytesIO(response.content)) as wheel:
        wheel.extractall(directory)
    sys.path.insert(0, str(directory))


def extract(query, tokenizer):
    import mwparserfromhell

    for page in query.get("pages", []):
        if page.get("ns") != 0:
            continue
        for rev in page.get("revisions", []):
            content = rev.get("slots", {}).get("main", {}).get("content", "")
            if not content or rev.get("parentid") != 0 or content.lstrip().startswith("#"):
                continue
            if not "2026-11-26" <= rev["timestamp"] < "2026-12-23":
                raise ValueError("Unexpected Wikipedia revision date")
            parsed = mwparserfromhell.parse(content)
            for tag in parsed.filter_tags(recursive=False):
                if str(tag.tag).lower() in {"ref", "references", "table", "gallery"}:
                    parsed.remove(tag)
            text = parsed.strip_code(normalize=True, collapse=True).strip()
            if len(text) >= 400:
                yield rev["revid"], tokenizer.encode(text, add_special_tokens=False, verbose=False)


def revisions(language, ids):
    import requests

    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "ContinualLearningAcademicPilot/0.1 (https://github.com/mlap1n/continual-learning)"
        )
        for start in range(0, len(ids), 50):
            params = dict(action="query", format="json", formatversion=2, maxlag=5, prop="revisions",
                          revids="|".join(map(str, ids[start:start + 50])),
                          rvprop="ids|timestamp|content", rvslots="main")
            for attempt in range(6):
                time.sleep(1 + attempt * 5)
                try:
                    response = session.get(f"https://{language}.wikipedia.org/w/api.php",
                                           params=params, timeout=60)
                    response.raise_for_status()
                    payload = response.json()
                    if "query" in payload and "continue" not in payload:
                        yield payload["query"]
                        break
                except requests.RequestException:
                    if attempt == 5:
                        raise
            else:
                raise RuntimeError(f"Incomplete Wikipedia response for {language} at {start}")


def build(splits, tokenizer):
    import torch

    install_parser()
    windows = {}
    for language in ("nl", "de"):
        selected = {k: v for k, v in splits.items() if k.split("_")[0] == language}
        ids = sorted({i for pairs in selected.values() for i, _ in pairs})
        docs = {}
        for query in revisions(language, ids):
            docs.update(extract(query, tokenizer))
        missing = set(ids) - docs.keys()
        if missing:
            raise ValueError(f"{language}: unavailable Wikipedia revisions {sorted(missing)}")
        for key, pairs in selected.items():
            windows[key] = torch.tensor([docs[i][257*j:257*(j+1)] for i, j in pairs])
    return windows
