"""Aggregate paired EOT repeats within each seed, then summarize three training seeds."""

import json
from pathlib import Path
import statistics

from .environment_experiment import atomic_json


def summarize_values(values):
    valid = [v for v in values if v is not None]
    return {
        "mean": statistics.mean(valid) if valid else None,
        "std_across_training_seeds": statistics.stdev(valid) if len(valid) > 1 else None,
        "defined_seeds": len(valid),
        "values": values,
    }


def aggregate(root: Path, config):
    rows = []
    summaries = {
        job["id"]: json.loads((root / job["output"] / "summary.json").read_text())
        for job in config["jobs"]
    }
    for condition in ("forest", "urban", "mixed"):
        jobs = sorted(
            [j for j in config["jobs"] if j["condition"] == condition], key=lambda j: j["seed"]
        )
        for split, domain in [("test", "forest"), ("test", "urban"), ("external", "forest")]:
            for control in ("clean", "solid", "shuffled", "learned"):
                seed_rows = []
                for job in jobs:
                    summary = summaries[job["id"]]
                    if summary["status"] != "completed":
                        raise ValueError("Incomplete run in aggregate")
                    repeats = summary["evaluation" if split == "test" else "external_evaluation"][
                        domain
                    ]
                    values = [r[control] for r in repeats]
                    rates = [r["clean_conditioned_failure"]["rate"] for r in values]
                    seed_rows.append(
                        {
                            "seed": job["seed"],
                            "AP50": statistics.mean(r["AP50"] for r in values),
                            "failure_rate": statistics.mean(rates)
                            if all(r is not None for r in rates)
                            else None,
                            "clean_denominators": [
                                r["clean_conditioned_failure"]["denominator"] for r in values
                            ],
                            "lost_counts": [
                                r["clean_conditioned_failure"]["numerator"] for r in values
                            ],
                        }
                    )
                rows.append(
                    {
                        "condition": condition,
                        "split": split,
                        "domain": domain,
                        "control": control,
                        "AP50": summarize_values([r["AP50"] for r in seed_rows]),
                        "failure_rate": summarize_values([r["failure_rate"] for r in seed_rows]),
                        "seeds": seed_rows,
                    }
                )
    out = root / config["queue_directory"] / "report"
    atomic_json(
        out / "aggregate.json",
        {
            "rows": rows,
            "policy": "Mean of 3 paired EOT repeats within each seed, sample SD across 3 training seeds; null stays undefined",
            "scope": "OPEDD same-location held-out views; Mobima 6-image external challenge; dataset confounding",
        },
    )
    lines = [
        "# Forest / urban latent comparison",
        "",
        "Fixed official G; manual GT placement. This is an extension, not unchanged paper reproduction.",
        "",
        "OPEDD splits share a woodland clearing and recurring people. The independent Mobima challenge has only six images.",
        "",
        "| Train | Evaluation | Control | AP50 mean ± SD | Additional miss rate mean ± SD |",
        "| --- | --- | --- | --- | --- |",
    ]

    def formatted(value):
        if value["mean"] is None:
            return "undefined (zero clean denominator)"
        sd = value["std_across_training_seeds"]
        return (
            f"{100 * value['mean']:.2f}% ± {100 * sd:.2f}"
            if sd is not None
            else f"{100 * value['mean']:.2f}% (one defined seed)"
        )

    for row in rows:
        lines.append(
            f"| {row['condition']} | {row['split']}/{row['domain']} | {row['control']} | {formatted(row['AP50'])} | {formatted(row['failure_rate'])} |"
        )
    lines += [
        "",
        "See aggregate.json for every seed, numerator and denominator. AP50 lower and additional-miss rate higher indicate stronger detector suppression.",
        "No confidence interval or statistical significance is claimed. Forest/urban comparisons include camera, annotation and pose differences.",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(out / "results.md"), "rows": len(rows)}
