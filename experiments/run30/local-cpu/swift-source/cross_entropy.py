class ContinualTrainer:
    @torch.no_grad()
    def cross_entropy(self, windows):
        total, count = 0.0, 0
        for batch in windows.split(self.micro_batch):
            x, labels = next_tokens(batch.to(self.device))
            logits = self.model(x, use_cache=False).logits
            total += F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").item()
            count += labels.numel()
        return total / count
