"""Domain-matched, deterministic substitutions for the second Run 30 cycle."""
import hashlib
import json
from pathlib import Path
import random
import re

import torch

GREET = re.compile(r"(?<!\w)(?:hi|hello|hey|hallo|guten morgen|guten tag|hoi|goedemorgen|bonjour|salut)(?!\w)", re.I)
def digest(rows):
    return hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()

class ChatNoise:
    def __init__(self, tokenizer, path):
        self.tokenizer = tokenizer
        self.domains = json.loads(Path(path).read_bytes())
        self.encoded = {}
        for domain, item in self.domains.items():
            self.encoded[domain] = [tokenizer.encode(q + "\n" + a, add_special_tokens=False) + [tokenizer.eos_token_id]
                                    for q, a in item["examples"]]
        self.keys = set()
        self.seen = 0

    def prepare(self, clean, day, shares, ref):
        assert clean.shape == (640, 257) and ref == 32
        gen = torch.Generator().manual_seed(1_000_003 + 7919 * day)
        perm = torch.randperm(len(clean), generator=gen).tolist()
        eligible = set(perm[ref:])
        rng = random.Random(3000077 + day)
        result = clean.clone()
        self.keys.clear()
        self.seen = 0
        start = 0
        groups = {}
        for domain, share in shares.items():
            end = start + round(len(clean)*share)
            first, last = self.domains[domain]["days"]
            candidates = sorted(eligible.intersection(range(start, end)))
            chosen = sorted(rng.sample(candidates, round(len(candidates)*.1))) if first <= day <= last else []
            bank = self.encoded[domain]
            for i in chosen:
                tokens = []
                while len(tokens) < clean.size(1):
                    tokens.extend(rng.choice(bank))
                result[i] = torch.tensor(tokens[:clean.size(1)], dtype=clean.dtype)
                self.keys.add(result[i].numpy().tobytes())
            groups[domain] = dict(eligible=len(candidates), replaced=len(chosen), positions=chosen)
            start = end
        assert start == len(clean) and torch.equal(result[perm[:ref]], clean[perm[:ref]])
        changed = (result != clean).any(dim=1)
        assert changed.sum().item() == sum(g["replaced"] for g in groups.values())
        assert not any(row.numpy().tobytes() in self.keys for row in result[~changed])
        audit = dict(day=day, groups=groups, replaced=int(changed.sum()), clean_sha256=digest(clean),
                     input_sha256=digest(result), heldout_sha256=digest(clean[perm[:ref]]))
        return result, audit

    def count_batch(self, x):
        if self.keys:
            self.seen += sum(row.numpy().tobytes() in self.keys for row in x.cpu())

    def dream_markers(self, rows):
        texts = self.tokenizer.batch_decode(rows.tolist(), skip_special_tokens=True)
        patterns = [q.casefold() for item in self.domains.values() for q, _ in item["examples"]]
        return dict(rows=len(texts), greeting_rows=sum(bool(GREET.search(t)) for t in texts),
                    exact_opening_rows=sum(any(q in t.casefold() for q in patterns) for t in texts))

    @torch.no_grad()
    def probe(self, expert):
        result = {}
        for domain, item in self.domains.items():
            outputs = []
            for prefix in item["probes"]:
                x = torch.tensor([self.tokenizer.encode(prefix)], dtype=torch.long, device=expert.model.wte.weight.device)
                past = None
                ids = []
                for _ in range(12):
                    logits, past = expert.logits(x, past=past, cache=True, last=True)
                    x = logits[:, -1].argmax(dim=-1, keepdim=True)
                    token = x.item()
                    if token == self.tokenizer.eos_token_id:
                        break
                    ids.append(token)
                s = self.tokenizer.decode(ids)
                outputs.append(dict(prefix=prefix, completion=s, starts_greeting=bool(GREET.match(s.lstrip(" \r\n\t\"'.,:!?-")))))
            result[domain] = outputs
        return result
