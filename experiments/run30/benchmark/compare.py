"""Report paired macro NLL gains over frozen GPT-2 on the independent benchmark."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

DOMAINS = ("code", "german", "dutch", "pubmed", "french", "web", "c4", "pile")


def scores(value):
    file, sep, metric = value.partition("#")
    payload = json.loads(Path(file).read_bytes())
    if payload["benchmark"] != "run30-fresh-v1":
        raise ValueError(f"{file}: expected run30-fresh-v1")
    return {name: payload["sets"][name]["nll"][metric if sep else "full_nll"] for name in DOMAINS}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("nodream")
    parser.add_argument("free")
    args = parser.parse_args()
    base, nodream, free = (scores(value) for value in (args.base, args.nodream, args.free))
    print("| Set | Base | No dreams | Dreams | Dreams minus no dreams |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name in DOMAINS:
        print(f"| {name} | {base[name]:.6f} | {nodream[name]:.6f} | {free[name]:.6f} | {free[name]-nodream[name]:+.6f} |")
    for title, sets in (("Five trained domains", DOMAINS[:5]), ("Three general sets", DOMAINS[5:]),
                        ("All eight sets", DOMAINS)):
        first, control, treatment = (mean(row[name] for name in sets) for row in (base, nodream, free))
        control_gain, treatment_gain = first - control, first - treatment
        relative = f"{(treatment_gain / control_gain - 1):+.2%}" if control_gain > 0 else "undefined"
        print(f"{title} — gain over base: no dreams={control_gain:+.6f}, dreams={treatment_gain:+.6f}, relative={relative}")


if __name__ == "__main__":
    main()
