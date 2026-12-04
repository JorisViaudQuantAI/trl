"""Compare successful native GRPO runs against eager, retaining failure status."""
import json
from pathlib import Path

import torch

root = Path("diagnostic")
modes = ["eager", "inductor", "inductor-emulate"]
summary = {"runs": {}}


def relative(a, b):
    denom = b.double().norm().item()
    assert denom > 0
    return (a.double() - b.double()).norm().item() / denom


reference = None
baseline_batch = None
failed = False
for mode in modes:
    path = root / mode
    status = int((path / "exit_code").read_text())
    row = {"exit_code": status}
    summary["runs"][mode] = row
    if status != 0:
        failed = True
        continue
    report = json.loads((path / "compile_diagnostic.json").read_text())
    batch = json.loads((path / "batch.json").read_text())
    trace = torch.load(path / "trace.pt", weights_only=True, map_location="cpu")
    row["report"] = report
    if mode == "eager":
        reference, baseline_batch = trace, batch
    if reference is not None:
        assert trace["names"] == reference["names"] and trace["shapes"] == reference["shapes"]
        assert torch.equal(trace["initial"], reference["initial"]), "Initial parameters differ"
        assert batch == baseline_batch, "Initial scoring batch differs"
        for key in ["gradients", "updates", "cumulative"]:
            row[key + "_relative_l2_vs_eager"] = [
                relative(a, b) for a, b in zip(trace[key], reference[key], strict=True)
            ]
    else:
        row["comparison"] = "eager baseline unavailable"

(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(int(failed))
