"""Exhaustive day-one checkpoint verification without another optimizer update."""
import torch


def compare(actual, expected, key):
    if isinstance(expected, torch.Tensor):
        if actual.dtype != expected.dtype or not torch.equal(actual.detach().cpu(), expected.cpu()):
            raise RuntimeError(f"Different tensor after restore: {key}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise RuntimeError(f"Missing keys after restore: {key}")
        for name, value in expected.items():
            compare(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, (list, tuple)):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{key}[{i}]")
    elif actual != expected:
        raise RuntimeError(f"Different value after restore: {key}")


def verify_restart(path, replicas, store, refs):
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    for i, replica in enumerate(replicas):
        compare(replica.state(), saved["expert"], f"replica-{i}")
    compare(store.state(), saved["store"], "store")
    compare(refs.state(), saved["refs"], "refs")
    compare(torch.get_rng_state(), saved["cpu_rng"], "cpu_rng")
    compare(torch.cuda.get_rng_state_all(), saved["gpu_rng"], "gpu_rng")
