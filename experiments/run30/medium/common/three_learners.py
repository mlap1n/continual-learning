"""Synchronous data-parallel full Adam over an uneven global batch, in one process."""
import concurrent.futures
import math
import threading
import time

import torch
import torch.nn.functional as F

import replay_runtime as G

# Bound simultaneous high-power microbatches without changing the three-way reduction.
compute_slots = threading.BoundedSemaphore(2)

class Replica:
    def __init__(self, expert, cache, index):
        self.expert = expert
        self.cache = cache
        self.index = index
        self.params = expert.params()
        self.flat = torch.empty(sum(p.numel() for p in self.params), device=index, dtype=torch.float32)
        self.views = [t.view_as(p) for t, p in zip(self.flat.split([p.numel() for p in self.params]), self.params)]

    def backward(self, rows, mode, total_rows=16):
        with torch.cuda.device(self.index):
            self.flat.zero_()
            for p, view in zip(self.params, self.views):
                p.grad = view
            total_loss = torch.zeros((), device=self.index)
            for part in rows.split(2 if mode=="text" else 3):
                with compute_slots:
                    b = part.long().to(self.index)
                    logits, _ = self.expert.logits(b[:, :-1])
                    if mode=="text":
                        value = F.cross_entropy(logits.flatten(0, 1), b[:, 1:].reshape(-1), reduction="sum")
                    else:
                        values, indices = zip(*(self.cache[row.numpy().tobytes()] for row in part))
                        target = (torch.stack(values).to(self.index), torch.stack(indices).to(self.index))
                        lp = logits.log_softmax(-1)
                        value = -(G.dream_target(lp, target) * lp).sum()
                        del lp, target
                    loss = value / (total_rows*(b.shape[1]-1))
                    loss.backward()
                    total_loss += loss.detach()
                    del loss, value, logits
                    torch.cuda.synchronize(self.index)
            return total_loss.item()

    def update(self, clip, lr):
        with compute_slots, torch.cuda.device(self.index):
            norm = torch.linalg.vector_norm(self.flat)
            if not torch.isfinite(norm).item():
                raise RuntimeError(f"Nonfinite gradient on replica {self.index}")
            self.flat.mul_((clip/(norm+1e-6)).clamp(max=1.))
            self.expert.set_lr(lr)
            self.expert.opt.step()
            torch.cuda.synchronize(self.index)
            return norm.item()

    def weights(self):
        return torch.cat([p.detach().view(-1)[::max(1,p.numel()//17)][:17] for p in self.params]).cpu()

class ThreeLearners:
    def __init__(self, experts, cache):
        self.replicas = [Replica(expert, cache, i) for i, expert in enumerate(experts)]
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="learner")
        self.sequence = 0

    def backward(self, rows, mode):
        shards = torch.tensor_split(rows, 3)
        assert [len(x) for x in shards]==[6,5,5]
        work = [self.pool.submit(r.backward, shard, mode) for r,shard in zip(self.replicas,shards)]
        loss = sum(f.result() for f in work)
        flat = [r.flat for r in self.replicas]
        torch.cuda.nccl.all_reduce(flat, op=torch.cuda.nccl.SUM)
        for i in range(3):
            torch.cuda.synchronize(i)
        return loss

    def step(self, rows, mode, clip, lr):
        t = time.monotonic()
        loss = self.backward(rows, mode)
        fs = [self.pool.submit(r.update, clip, lr) for r in self.replicas]
        norms = [f.result() for f in fs]
        if max(norms)-min(norms)>1e-5*max(1.,max(norms)) or not math.isfinite(loss):
            raise RuntimeError(f"Replicas disagree on global grad norm: {norms}, loss {loss}")
        self.sequence+=1
        if self.sequence in (1,2) or self.sequence%388==0:
            samples=[r.weights() for r in self.replicas]
            if not all(torch.equal(samples[0],x) for x in samples[1:]):
                raise RuntimeError("Replica weights diverged after synchronized Adam update")
        return loss, time.monotonic()-t, norms

    def check(self, rows, mode):
        # Compare the same 16 rows before any optimizer update. The reference is
        # accumulated in microbatches on one GPU and uses the same objective.
        r = self.replicas[0]
        stride = max(1,r.flat.numel()//32768)
        serial_loss=r.backward(rows, mode)
        ref=r.flat[::stride].clone()
        ref_norm=r.flat.norm().item()
        parallel_loss=self.backward(rows, mode)
        candidate=r.flat[::stride]
        diff=(candidate-ref).norm().item()/max(1e-12,ref.norm().item())
        norms=[rep.flat.norm().item() for rep in self.replicas]
        if diff>8e-4 or abs(serial_loss-parallel_loss)>2e-5 or any(abs(v-ref_norm)>3e-4*max(ref_norm,1e-6) for v in norms):
            raise RuntimeError(f"Global batch mismatch in {mode}: {diff}, {ref_norm}, {norms}, {serial_loss}, {parallel_loss}")
        return dict(mode=mode,split=[6,5,5],serial_loss=serial_loss,three_gpu_loss=parallel_loss,
                    relative_gradient_error=diff,serial_gradient_norm=ref_norm,replica_gradient_norms=norms)
