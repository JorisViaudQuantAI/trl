"""Diagnostic for TRL issue #8754; not a proposed production fix.

Compare old-policy log-probs to the first loss forward, then rescore that
same batch with the original and loss models in both grad modes.
Single-device only. No external logging or checkpoint saving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accelerate
import datasets
import torch
import transformers
from datasets import Dataset

import trl
from trl import GRPOConfig, GRPOTrainer


def describe(model):
    return {
        "type": type(model).__name__,
        "compiled": isinstance(model, torch._dynamo.eval_frame.OptimizedModule),
        "training": model.training,
    }


def summarize(current, old, mask):
    delta = (current.float() - old.float())[mask]
    if delta.numel() == 0:
        raise RuntimeError("No valid completion tokens; cannot compare log-probabilities")
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite log-probability differences")
    return {
        "num_tokens": delta.numel(),
        "max_abs_logprob_diff": delta.abs().max().item(),
        "mean_abs_logprob_diff": delta.abs().mean().item(),
        "signed_min": delta.min().item(),
        "signed_max": delta.max().item(),
        "ratio_min": delta.exp().min().item(),
        "ratio_max": delta.exp().max().item(),
    }


class DiagnosticTrainer(GRPOTrainer):
    _capture = False
    _training_call = None

    def _get_per_token_logps_and_entropies(self, model, *args, **kwargs):
        result = super()._get_per_token_logps_and_entropies(model, *args, **kwargs)
        if self._capture and torch.is_grad_enabled():
            self._training_call = (model, args, kwargs, result[0].detach())
        return result

    def _compute_loss(self, model, inputs):
        if self.state.global_step != 0:
            return super()._compute_loss(model, inputs)
        self._capture = True
        self._training_call = None
        try:
            loss = super()._compute_loss(model, inputs)
        finally:
            self._capture = False
        if self._training_call is None:
            raise RuntimeError("The expected grad-enabled scoring call was not captured")
        actual_model, args, kwargs, current = self._training_call
        old = inputs.get("old_per_token_logps")
        if old is None:
            raise RuntimeError("No old-policy log-probs: enable num_iterations=2")
        mask = inputs["completion_mask"].bool()
        if "tool_mask" in inputs:
            mask = mask & inputs["tool_mask"].bool()
        if self.accelerator.num_processes != 1:
            raise RuntimeError("This diagnostic is intentionally single-process only")
        original_params = list(self.model.parameters())
        wrapped_params = list(actual_model.parameters())
        shared = len(original_params) == len(wrapped_params) and all(
            a is b for a, b in zip(original_params, wrapped_params, strict=True)
        )
        report = {
            "versions": {
                "torch": torch.__version__,
                "trl": trl.__version__,
                "transformers": transformers.__version__,
                "accelerate": accelerate.__version__,
                "datasets": datasets.__version__,
            },
            "step": int(self.state.global_step),
            "device": str(current.device),
            "original": describe(self.model),
            "loss_model": describe(actual_model),
            "same_model_object": self.model is actual_model,
            "same_parameter_objects": shared,
            "actual_training_vs_saved": summarize(current, old, mask),
        }
        if not shared:
            raise RuntimeError("Original and wrapped model do not share parameter objects")
        # Use the exact same arguments captured in the real loss forward.
        # No model mode switches or optimizer updates; dropout is disabled.
        outputs = {}
        for name, candidate in [("original", self.model), ("wrapped", actual_model)]:
            for grad in (False, True):
                tag = f"{name}_{'grad' if grad else 'no_grad'}"
                with torch.set_grad_enabled(grad):
                    logps, _, _ = super()._get_per_token_logps_and_entropies(candidate, *args, **kwargs)
                    outputs[tag] = logps.detach()
        pairs = [
            ("original_no_grad", "original_grad"),
            ("wrapped_no_grad", "wrapped_grad"),
            ("original_no_grad", "wrapped_no_grad"),
            ("original_grad", "wrapped_grad"),
            ("wrapped_grad", "original_no_grad"),
        ]
        report["controlled_comparisons"] = {
            f"{a}_vs_{b}": summarize(outputs[a], outputs[b], mask) for a, b in pairs
        }
        report["vs_saved_old"] = {tag: summarize(out, old, mask) for tag, out in outputs.items()}
        report["vs_actual_training"] = {tag: summarize(out, current, mask) for tag, out in outputs.items()}
        self._training_call = None
        print(json.dumps(report, indent=2), flush=True)
        Path(self.args.output_dir, "compile_diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
        return loss


def reward(completions, **kwargs):
    return [float(len(set(text.split()))) for text in completions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    output = args.output_dir or f"grpo-diagnostic-{args.dtype}-{args.backend if args.compile else 'eager'}"
    Path(output).mkdir(parents=True, exist_ok=True)
    trainer = DiagnosticTrainer(
        model=args.model,
        train_dataset=Dataset.from_dict({"prompt": ["List words beginning with A."]}),
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=output,
            model_init_kwargs={"dtype": dtype},
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            steps_per_generation=1,
            num_generations=2,
            num_iterations=2,
            max_completion_length=args.length,
            generation_kwargs={"min_new_tokens": args.length},
            max_steps=1,
            gradient_checkpointing=False,
            disable_dropout=True,
            beta=0.0,
            use_vllm=False,
            use_cpu=args.cpu,
            bf16=args.dtype == "bf16",
            fp16=False,
            torch_compile=args.compile,
            torch_compile_backend=args.backend if args.compile else None,
            seed=42,
            save_strategy="no",
            report_to="none",
        ),
    )
    trainer.train()


if __name__ == "__main__":
    main()
