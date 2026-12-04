"""Native GRPO CPU follow-up for issue #8754 (AI-assisted diagnostic, not a fix)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig
from diagnose_grpo_compile import DiagnosticTrainer

FIXED = [list(range(16, 24)), list(range(24, 32))]


def reward(completion_ids, **kwargs):
    mapping = {tuple(FIXED[0]): 1.0, tuple(FIXED[1]): 0.0}
    assert sorted(tuple(ids) for ids in completion_ids) == sorted(mapping), completion_ids
    return [mapping[tuple(ids)] for ids in completion_ids]


class FixedTrainer(DiagnosticTrainer):
    def _generate_single_turn(self, prompt_ids, images, multimodal_fields,
                              num_generations, has_tool_images=False):
        assert self.accelerator.num_processes == 1
        assert num_generations == len(prompt_ids) == 2 and prompt_ids[0] == prompt_ids[1]
        assert images is None and not multimodal_fields and not has_tool_images
        special = set(self._tokenizer.all_special_ids) | set(self.eos_token_ids)
        assert not special.intersection(FIXED[0] + FIXED[1])
        assert max(FIXED[1]) < min(len(self._tokenizer), self.model.config.vocab_size)
        return [ids.copy() for ids in FIXED], None, None

    def _compute_loss(self, model, inputs):
        assert inputs["completion_mask"].bool().all()
        assert sorted(tuple(ids) for ids in inputs["completion_ids"].tolist()) == sorted(map(tuple, FIXED))
        advantages = inputs["advantages"].detach().float()
        assert torch.isfinite(advantages).all() and advantages.min() < 0 < advantages.max()
        if self.state.global_step == 0:
            Path(self.args.output_dir, "batch.json").write_text(json.dumps({
                "completion_ids": inputs["completion_ids"].tolist(),
                "prompt_ids": inputs["prompt_ids"].tolist(),
                "advantages": advantages.tolist(),
                "rewards_by_completion": [1.0, 0.0],
            }, indent=2))
        return super()._compute_loss(model, inputs)


class Trace(TrainerCallback):
    def __init__(self, model, out):
        self.params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.out = out
        self.initial = self.vector()
        self.previous = self.initial
        self.grads = []
        self.updates = []
        self.cumulative = []

    def vector(self, gradient=False):
        parts = []
        for name, p in self.params:
            if gradient:
                value = p.grad
                if value is None:
                    value = torch.zeros_like(p)
            else:
                value = p
            parts.append(value.detach().float().cpu().reshape(-1))
        result = torch.cat(parts)
        assert torch.isfinite(result).all()
        return result

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Gradient clipping is disabled; these are the gradients passed to the optimizer.
        grad = self.vector(gradient=True)
        assert grad.norm() > 0
        self.grads.append(grad)

    def on_step_end(self, args, state, control, **kwargs):
        current = self.vector()
        self.updates.append(current - self.previous)
        self.cumulative.append(current - self.initial)
        self.previous = current

    def save(self):
        assert len(self.grads) == len(self.updates) == len(self.cumulative) == 4
        assert self.updates[0].norm() > 0
        torch.save({"initial": self.initial, "names": [n for n, _ in self.params],
                    "shapes": [list(p.shape) for _, p in self.params],
                    "gradients": self.grads, "updates": self.updates,
                    "cumulative": self.cumulative}, self.out / "trace.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eager", "inductor", "inductor-emulate"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    cli = parser.parse_args()
    out = Path(cli.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    from torch._inductor import config as inductor_config
    emulate = cli.mode == "inductor-emulate"
    assert inductor_config.emulate_precision_casts == emulate, (
        cli.mode, inductor_config.emulate_precision_casts,
        os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS"))
    assert torch.__version__.split("+")[0] == "2.15.0"
    torch.manual_seed(42)
    trainer = FixedTrainer(
        model=cli.model,
        train_dataset=Dataset.from_dict({"prompt": ["List words beginning with A."]}),
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=str(out), model_init_kwargs={"dtype": torch.bfloat16},
            per_device_train_batch_size=2, gradient_accumulation_steps=1,
            steps_per_generation=1, num_generations=2, num_iterations=2,
            max_completion_length=8, mask_truncated_completions=False,
            max_steps=4, gradient_checkpointing=False, disable_dropout=True,
            beta=0.0, use_vllm=False, use_cpu=True, bf16=True, fp16=False,
            loss_type="grpo", importance_sampling_level="token",
            learning_rate=1e-4, lr_scheduler_type="constant", optim="adamw_torch",
            weight_decay=0.0, max_grad_norm=0.0,
            torch_compile=cli.mode != "eager",
            torch_compile_backend="inductor" if cli.mode != "eager" else None,
            seed=42, data_seed=42, save_strategy="no", report_to="none",
            logging_steps=1,
        ),
    )
    trace = Trace(trainer.model, out)
    trainer.add_callback(trace)
    trainer.train()
    trace.save()
    report = json.loads((out / "compile_diagnostic.json").read_text())
    assert report["same_parameter_objects"] and report["step"] == 0
    assert report["loss_model"]["compiled"] == (cli.mode != "eager")
    assert report["actual_training_vs_saved"]["num_tokens"] == 16
    report["mode"] = cli.mode
    report["emulate_precision_casts"] = emulate
    report["steps"] = trainer.state.global_step
    report["initial_sha256"] = hashlib.sha256(trace.initial.numpy().tobytes()).hexdigest()
    report["gradient_norms"] = [x.norm().item() for x in trace.grads]
    report["update_norms"] = [x.norm().item() for x in trace.updates]
    (out / "compile_diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
