"""Paired routed, known-domain and retrospective best-adapter evaluations."""
import torch

from fixed_core import DOMAINS, PREFIX


def routes(exp, hidden):
    if exp.fixed:
        return exp.router.choose(hidden[:, :PREFIX].mean(1).cpu())
    return torch.zeros(len(hidden), dtype=torch.long)


@torch.no_grad()
def evaluate(exp, encode, token_loss):
    from time import monotonic

    started = monotonic()
    result = {}
    seen = exp.router.count.nonzero().flatten().tolist() if exp.fixed else [0]
    available = seen or [-1]
    device = exp.model.device
    for domain, rows in exp.data["val"].items():
        metrics = {"routed_ce": [], "routed_suffix": [], "oracle_ce": [], "oracle_suffix": [], "best_suffix": []}
        counts = {str(owner): 0 for owner in [-1, *seen]}
        true_owner = DOMAINS.index(domain) if exp.fixed and domain in DOMAINS else None
        for batch in rows[:exp.val_n].split(4):
            hidden = encode(exp.model, batch).to(device)
            targets = batch[:, 1:].to(device, dtype=torch.long)
            chosen = routes(exp, hidden)
            base = exp.head.base(hidden)
            ce, suffix = {}, {}
            for owner in available:
                logits = base if owner < 0 else base + exp.head.adapters[owner](hidden)
                nll = token_loss(logits, targets)
                ce[owner] = nll.mean(1).cpu()
                suffix[owner] = nll[:, PREFIX-1:].mean(1).cpu()
            for row, owner in enumerate(chosen.tolist()):
                counts[str(owner)] += 1
                metrics["routed_ce"].append(float(ce[owner][row]))
                metrics["routed_suffix"].append(float(suffix[owner][row]))
                metrics["best_suffix"].append(min(float(value[row]) for value in suffix.values()))
            if true_owner is not None:
                if true_owner in ce:
                    metrics["oracle_ce"].extend(ce[true_owner].tolist())
                    metrics["oracle_suffix"].extend(suffix[true_owner].tolist())
                else:
                    nll = token_loss(base, targets)
                    metrics["oracle_ce"].extend(nll.mean(1).tolist())
                    metrics["oracle_suffix"].extend(nll[:, PREFIX-1:].mean(1).tolist())
        result[domain] = {key: sum(values)/len(values) for key, values in metrics.items() if values}
        result[domain]["route_counts"] = counts
        if true_owner is not None and true_owner in seen:
            result[domain]["route_accuracy"] = counts[str(true_owner)] / exp.val_n

    drift_sum, drift_tokens = 0.0, 0
    for batch in exp.data["samples"][:exp.drift_n, :257].split(2):
        hidden = encode(exp.model, batch).to(device)
        base_logits = exp.head.base(hidden)
        base = base_logits.log_softmax(-1)
        for i, owner in enumerate(routes(exp, hidden).tolist()):
            if owner >= 0:
                current = (base_logits[i] + exp.head.adapters[owner](hidden[i])).log_softmax(-1)
                drift_sum += float((base[i].exp() * (base[i]-current)).sum())
            drift_tokens += hidden.shape[1]
    return dict(sets=result, kl_to_initial=drift_sum/drift_tokens, eval_s=monotonic()-started)
