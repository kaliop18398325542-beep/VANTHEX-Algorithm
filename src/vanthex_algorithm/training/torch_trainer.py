"""Mixed-precision and token-weighted gradient-accumulation trainer."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any


class TorchSequenceTrainer:
    """Train a VANTHEX Torch model with AMP and token-exact accumulation.

    Gradients are accumulated from summed token losses and normalized once by
    the total number of target tokens in the update window. This makes updates
    invariant to uneven microbatch sizes, including a partial final window.
    """

    def __init__(
        self, model, optimizer, *, accumulation_steps: int = 1,
        max_grad_norm: float | None = 1.0, scheduler=None,
        autocast_dtype=None, scaler=None,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("TorchSequenceTrainer requires vanthex-algorithm[torch]") from exc
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer")
        if (not isinstance(accumulation_steps, int) or isinstance(accumulation_steps, bool)
                or accumulation_steps < 1):
            raise ValueError("accumulation_steps must be a positive integer")
        if max_grad_norm is not None and (
            not isinstance(max_grad_norm, (int, float)) or isinstance(max_grad_norm, bool)
            or max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be positive or None")
        parameter = next(model.parameters(), None)
        if parameter is None:
            raise ValueError("model must expose parameters")
        if autocast_dtype is not None and autocast_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("autocast_dtype must be torch.float16, torch.bfloat16, or None")
        if scaler is not None and not all(hasattr(scaler, name) for name in ("scale", "unscale_", "step", "update", "get_scale")):
            raise TypeError("scaler must provide scale(), unscale_(), step(), update(), and get_scale()")
        if scheduler is not None and not hasattr(scheduler, "step"):
            raise TypeError("scheduler must provide step()")
        self.torch, self.model, self.optimizer = torch, model, optimizer
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else None
        self.scheduler, self.autocast_dtype, self.scaler = scheduler, autocast_dtype, scaler
        self.device = parameter.device
        self.micro_steps = 0
        self.accumulated_tokens = 0
        self.optimizer_steps = 0
        self.optimizer.zero_grad(set_to_none=True)

    def _autocast(self):
        if self.autocast_dtype is None:
            return nullcontext()
        return self.torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype, enabled=True)

    def _clear_window(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.micro_steps = 0
        self.accumulated_tokens = 0

    def train_batch(self, input_ids, target_ids) -> dict[str, Any]:
        """Accumulate one microbatch; normalize by all tokens at update time."""
        torch = self.torch
        inputs = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        targets = torch.as_tensor(target_ids, dtype=torch.long, device=self.device)
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        if targets.ndim == 1:
            targets = targets.unsqueeze(0)
        dimensions = getattr(self.model, "dimensions", None)
        if dimensions is None:
            raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
        if inputs.ndim != 2 or targets.shape != inputs.shape or inputs.numel() == 0:
            raise ValueError("input_ids and target_ids must have matching non-empty [batch, sequence] shapes")
        if inputs.shape[1] > dimensions.max_sequence_length:
            raise ValueError("training sequence exceeds model position capacity")
        if (torch.any(inputs < 0) or torch.any(inputs >= dimensions.vocabulary_size)
                or torch.any(targets < 0) or torch.any(targets >= dimensions.vocabulary_size)):
            raise ValueError("input or target token is outside the vocabulary")

        self.model.train()
        with self._autocast():
            logits = self.model(inputs)
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, dimensions.vocabulary_size),
                targets.reshape(-1), reduction="sum",
            )
        if not torch.isfinite(loss_sum).item():
            self._clear_window()
            raise FloatingPointError("training loss is non-finite")
        token_count = int(targets.numel())
        if self.scaler is None:
            loss_sum.backward()
        else:
            self.scaler.scale(loss_sum).backward()
        self.micro_steps += 1
        self.accumulated_tokens += token_count

        updated, grad_norm = False, None
        window_micro_steps = self.micro_steps
        if self.micro_steps == self.accumulation_steps:
            grad_norm, updated = self._apply_update()
        return {
            "loss": float(loss_sum.detach().item()) / token_count,
            "tokens": token_count,
            "micro_steps": window_micro_steps,
            "optimizer_updated": updated,
            "optimizer_steps": self.optimizer_steps,
            "grad_norm": grad_norm,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def _apply_update(self) -> tuple[float | None, bool]:
        torch = self.torch
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        if not parameters:
            self._clear_window()
            raise RuntimeError("no model gradients were produced")
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        token_count = self.accumulated_tokens
        if token_count < 1:
            self._clear_window()
            raise RuntimeError("gradient accumulation window contains no tokens")
        for parameter in parameters:
            parameter.grad.div_(token_count)
        if any(not torch.isfinite(p.grad).all().item() for p in parameters):
            self._clear_window()
            raise FloatingPointError("training gradients contain non-finite values")
        if self.max_grad_norm is None:
            norm = torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(p.grad.detach().float()) for p in parameters
            ])).item()
        else:
            norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm, error_if_nonfinite=True).item()

        updated = True
        if self.scaler is None:
            self.optimizer.step()
        else:
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            updated = self.scaler.get_scale() >= old_scale
        if updated:
            self.optimizer_steps += 1
            if self.scheduler is not None:
                scheduled_rate = self.scheduler.step()
                # Native PyTorch schedulers update optimizer.param_groups and
                # return None; VANTHEX scalar schedulers return the new rate.
                if isinstance(scheduled_rate, (int, float)) and not isinstance(scheduled_rate, bool):
                    for group in self.optimizer.param_groups:
                        group["lr"] = float(scheduled_rate)
        self._clear_window()
        return float(norm), updated

    def flush(self) -> dict[str, Any]:
        """Apply the pending window using its actual total target-token count."""
        if self.micro_steps == 0:
            return {"optimizer_updated": False, "optimizer_steps": self.optimizer_steps}
        grad_norm, updated = self._apply_update()
        return {
            "optimizer_updated": updated,
            "optimizer_steps": self.optimizer_steps,
            "grad_norm": grad_norm,
        }


def train_torch_sequence_epoch(trainer: TorchSequenceTrainer, batches) -> dict[str, Any]:
    """Consume (input_ids, target_ids) batches and flush the final window."""
    if not isinstance(trainer, TorchSequenceTrainer):
        raise TypeError("trainer must be a TorchSequenceTrainer")
    batch_count, token_count, weighted_loss = 0, 0, 0.0
    for batch in batches:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("each training batch must be an (input_ids, target_ids) pair")
        metrics = trainer.train_batch(batch[0], batch[1])
        batch_count += 1
        token_count += metrics["tokens"]
        weighted_loss += metrics["loss"] * metrics["tokens"]
    flush_metrics = trainer.flush()
    return {
        "batches": batch_count,
        "tokens": token_count,
        "mean_loss": weighted_loss / token_count if token_count else 0.0,
        "optimizer_steps": trainer.optimizer_steps,
        "final_optimizer_updated": flush_metrics["optimizer_updated"],
        "final_grad_norm": flush_metrics.get("grad_norm"),
    }



def evaluate_torch_sequence_epoch(model, batches, *, autocast_dtype=None) -> dict[str, Any]:
    """Evaluate token-mean next-token loss without changing model parameters.

    The model's prior train/eval mode is restored even if batch validation or
    forward execution fails. Metrics are weighted by target-token count.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("evaluate_torch_sequence_epoch requires vanthex-algorithm[torch]") from exc
    if autocast_dtype is not None and autocast_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("autocast_dtype must be torch.float16, torch.bfloat16, or None")
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("model must expose parameters")
    dimensions = getattr(model, "dimensions", None)
    if dimensions is None:
        raise TypeError("model must be a VANTHEX TorchSequenceFoundation")
    device = parameter.device
    was_training = model.training
    batch_count, token_count, total_loss = 0, 0, 0.0
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                    raise ValueError("each evaluation batch must be an (input_ids, target_ids) pair")
                inputs = torch.as_tensor(batch[0], dtype=torch.long, device=device)
                targets = torch.as_tensor(batch[1], dtype=torch.long, device=device)
                if inputs.ndim == 1:
                    inputs = inputs.unsqueeze(0)
                if targets.ndim == 1:
                    targets = targets.unsqueeze(0)
                if inputs.ndim != 2 or targets.shape != inputs.shape or inputs.numel() == 0:
                    raise ValueError("input_ids and target_ids must have matching non-empty [batch, sequence] shapes")
                if inputs.shape[1] > dimensions.max_sequence_length:
                    raise ValueError("evaluation sequence exceeds model position capacity")
                if (torch.any(inputs < 0) or torch.any(inputs >= dimensions.vocabulary_size)
                        or torch.any(targets < 0) or torch.any(targets >= dimensions.vocabulary_size)):
                    raise ValueError("input or target token is outside the vocabulary")
                context = (torch.autocast(device_type=device.type, dtype=autocast_dtype)
                           if autocast_dtype is not None else nullcontext())
                with context:
                    logits = model(inputs)
                    loss_sum = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, dimensions.vocabulary_size),
                        targets.reshape(-1), reduction="sum",
                    )
                if not torch.isfinite(loss_sum).item():
                    raise FloatingPointError("evaluation loss is non-finite")
                tokens = int(targets.numel())
                total_loss += float(loss_sum.item())
                token_count += tokens
                batch_count += 1
    finally:
        model.train(was_training)
    mean_loss = total_loss / token_count if token_count else 0.0
    return {
        "batches": batch_count,
        "tokens": token_count,
        "mean_loss": mean_loss,
        "perplexity": float(torch.exp(torch.tensor(mean_loss, dtype=torch.float64)).item()) if token_count else 0.0,
    }
