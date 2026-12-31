"""Measurements and phase boundaries for the paired generator-feedback study."""
import math
import torch


def next_token_kl(base_logp, student_logp):
    """KL(base || student), averaged over fixed positions, one value per window."""
    if base_logp.shape != student_logp.shape or base_logp.ndim != 3:
        raise ValueError("Expected equal window, position and vocabulary dimensions")
    return (base_logp.exp() * (base_logp - student_logp)).sum(-1).mean(-1)


@torch.no_grad()
def prepare_teacher(teacher, student, arm, phase_index):
    if arm not in ("fixed", "rolling"):
        raise ValueError(arm)
    if arm == "rolling" and phase_index > 0:
        teacher.load_state_dict(student.state_dict(), strict=True)
    teacher.requires_grad_(False).eval()


def phase_one_parity(fixed, rolling):
    for key in ("generated", "source_ids"):
        if fixed[key] != rolling[key]:
            raise ValueError(f"Different phase-one {key}")
    pairs = [(fixed["step_losses"], rolling["step_losses"])]
    for key in ("per_window", "kl_per_window"):
        if fixed[key].keys() != rolling[key].keys():
            raise ValueError(f"Different {key} domains")
        pairs.extend((values, rolling[key][domain]) for domain, values in fixed[key].items())
    errors = []
    for left, right in pairs:
        if len(left) != len(right) or not left:
            raise ValueError("Different phase-one measurement shapes")
        errors.extend(abs(x-y) for x,y in zip(left,right))
    if not all(map(math.isfinite,errors)) or max(errors) > 1e-5:
        raise ValueError(f"Phase-one numerical mismatch: {max(errors)}")
    return {"generated_windows": len(fixed["generated"]), "max_metric_error": max(errors),
            "student_probes_identical": fixed["end_signature"] == rolling["end_signature"]}
