"""Aggregate fixed-parent continuation experiments across paired training seeds."""

from pathlib import Path
import csv
import json
import statistics

from .config import file_sha256, save_json

METHODS = ["baseline_restart", "selection_continue", "joint"]
LABELS = {
    "baseline_restart": "전체 거리 재시작",
    "selection_continue": "선택 전용 추가 학습",
    "joint": "선택·형태 공동 학습",
}
SEEDS = [42, 43, 44]
DISTANCES = ["overall", "3.0", "4.5", "6.0", "7.5", "9.0"]
EXISTING = {
    "baseline_restart": "advtiles_baseline_restart_20261119",
    "selection_continue": "advtiles_selection_continue_20261119",
    "joint": "advtiles_crossbreed_joint_20261119",
}


def run_name(method, seed):
    if method not in METHODS or seed not in SEEDS:
        raise ValueError("Unsupported method or seed")
    return EXISTING[method] if seed == 42 else f"advtiles_3seed_{method}_s{seed}_20261119"


def sample_stats(values):
    if not values:
        raise ValueError("Empty observations")
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def paired_stats(first, second):
    seeds = sorted(set(first) & set(second))
    if not seeds:
        return {"seeds": []}
    differences = {str(seed): first[seed] - second[seed] for seed in seeds}
    return {
        "seeds": seeds,
        "differences_pp": differences,
        **sample_stats(list(differences.values())),
    }


def write_report(root, output, require_complete=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    root, out = Path(root), Path(output)
    out.mkdir(parents=True, exist_ok=True)
    records = {method: {} for method in METHODS}
    protocols = []
    initial_hashes = {method: set() for method in METHODS}
    for method in METHODS:
        for seed in SEEDS:
            folder = root / "outputs" / run_name(method, seed)
            if not (folder / "status.json").exists():
                continue
            status = json.loads((folder / "status.json").read_text())
            if status["status"] != "completed":
                continue
            config = json.loads((folder / "config.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
            assert status["epoch"] == summary["epoch"] == 200
            assert status["best_epoch"] == summary["best_epoch"]
            assert config["seed"] == seed and config["epochs"] == 200 and config["batch_size"] == 32
            assert (
                config["lr"] == 0.01
                and config["shape_lr"] == 0.001
                and config["weight_decay"] == 0.01
            )
            assert config["validation_seed"] == 271828 and config["test_seed"] == 314159
            assert config["temperature"] == {"start": 2.0, "end": 0.1, "schedule_epochs": 200}
            assert config["early_stopping"] is False
            assert all(summary["checks"].values())
            assert (
                file_sha256(Path(config["initialization"]["path"]))
                == config["initialization"]["sha256"]
            )
            initial_hashes[method].add(config["initialization"]["sha256"])
            protocols.append(config["parent_protocol"])
            key = "joint_best" if method == "joint" else "continued_best"
            last_key = "joint_last" if method == "joint" else "continued_last"
            metrics = summary["tests"][key]
            assert metrics["count"] == 6080 and metrics["clean_detected"] == 4792
            assert (
                abs(metrics["clean_conditioned_asr"] - metrics["clean_conditioned_failures"] / 4792)
                < 1e-12
            )
            records[method][seed] = {
                "seed": seed,
                "source_run": str(folder),
                "best_epoch": status["best_epoch"],
                "metrics": metrics,
                "last_metrics": summary["tests"][last_key],
                "checks": summary["checks"],
                "best_checkpoint_sha256": file_sha256(folder / "best.pt"),
                "config_sha256": file_sha256(folder / "config.json"),
                "initial_checkpoint_sha256": config["initialization"]["sha256"],
            }
    assert protocols and all(p == protocols[0] for p in protocols)
    assert all(len(values) <= 1 for values in initial_hashes.values())
    assert initial_hashes["joint"] == initial_hashes["selection_continue"]
    count = sum(len(v) for v in records.values())
    if require_complete and count != 9:
        raise ValueError(f"Expected all nine runs, got {count}")
    aggregates = {}
    for method in METHODS:
        aggregates[method] = {}
        for distance in DISTANCES:
            values = [
                100
                * (
                    r["metrics"]["clean_conditioned_asr"]
                    if distance == "overall"
                    else r["metrics"]["by_distance"][distance]["clean_conditioned_asr"]
                )
                for r in records[method].values()
            ]
            if values:
                aggregates[method][distance] = sample_stats(values)
    vectors = {
        method: {seed: r["metrics"]["clean_conditioned_asr"] * 100 for seed, r in values.items()}
        for method, values in records.items()
    }
    differences = {
        "joint_minus_selection": paired_stats(vectors["joint"], vectors["selection_continue"]),
        "joint_minus_baseline_restart": paired_stats(vectors["joint"], vectors["baseline_restart"]),
    }
    save_json(
        out / "aggregate.json",
        {
            "status": "completed" if count == 9 else "partial",
            "completed_runs": count,
            "records": records,
            "aggregates_percent": aggregates,
            "paired_differences_pp": differences,
            "scope": "fixed parent checkpoints; continuation training seeds only; sample SD across training seeds, not CI",
        },
    )
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "seed",
                "best_epoch",
                "distance",
                "ASR_percent",
                "failures",
                "clean_detected",
            ]
        )
        for method in METHODS:
            for seed, r in records[method].items():
                for d in DISTANCES:
                    m = r["metrics"] if d == "overall" else r["metrics"]["by_distance"][d]
                    writer.writerow(
                        [
                            method,
                            seed,
                            r["best_epoch"],
                            d,
                            m["clean_conditioned_asr"] * 100,
                            m["clean_conditioned_failures"],
                            m["clean_detected"],
                        ]
                    )

    def fmt(stats):
        if stats["sample_sd"] is None:
            return f"{stats['mean']:.2f}% (n=1)"
        return f"{stats['mean']:.2f} ± {stats['sample_sd']:.2f}%"

    table = [
        "| 방법 | 완료 seed | 전체 ASR 평균 ± 표본 SD | 3m | 4.5m | 6m | 7.5m | 9m |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    individuals = [
        "| 방법 | seed | best epoch | 전체 ASR | last ASR |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        if aggregates[method]:
            table.append(
                "| "
                + LABELS[method]
                + " | "
                + ", ".join(map(str, records[method]))
                + " | "
                + " | ".join(fmt(aggregates[method][d]) for d in DISTANCES)
                + " |"
            )
        for seed, r in records[method].items():
            individuals.append(
                f"| {LABELS[method]} | {seed} | {r['best_epoch']} | {r['metrics']['clean_conditioned_asr'] * 100:.2f}% | {r['last_metrics']['clean_conditioned_asr'] * 100:.2f}% |"
            )
    diff_lines = []
    for key, label in [
        ("joint_minus_selection", "공동 학습 − 선택 전용"),
        ("joint_minus_baseline_restart", "공동 학습 − 전체 거리 재시작"),
    ]:
        s = differences[key]
        if s["seeds"]:
            sd = "미산출(n=1)" if s["sample_sd"] is None else f"{s['sample_sd']:.3f}"
            diff_lines.append(
                f"- {label}: 같은 seed별 차이 평균 {s['mean']:+.3f}%p, 표본 SD {sd}, seed {s['seeds']}. 개별 차이: {s['differences_pp']}."
            )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for method in METHODS:
        if not aggregates[method]:
            continue
        means = [aggregates[method][d]["mean"] for d in DISTANCES[1:]]
        std = [aggregates[method][d]["sample_sd"] or 0 for d in DISTANCES[1:]]
        ax.errorbar(
            list(map(float, DISTANCES[1:])),
            means,
            yerr=std,
            marker="o",
            capsize=3,
            label=f"{method} (n={len(records[method])})",
        )
    ax.set(
        title="Test ASR across continuation seeds (mean ± sample SD)",
        xlabel="Distance (m)",
        ylabel="ASR (%)",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "distance-mean-sd.png", dpi=150)
    plt.close(fig)
    for garment, index in [("shirt", 0), ("trousers", 1)]:
        fig, axes = plt.subplots(3, 3, figsize=(13, 10))
        for row, method in enumerate(METHODS):
            for col, seed in enumerate(SEEDS):
                ax = axes[row, col]
                if seed in records[method]:
                    r = records[method][seed]
                    p = (
                        Path(r["source_run"])
                        / f"patterns/texture_{index}_{r['best_epoch']:04d}.png"
                    )
                    ax.imshow(Image.open(p))
                    ax.set_title(f"{method}\nseed {seed}, best +{r['best_epoch']}", fontsize=9)
                else:
                    ax.text(0.5, 0.5, f"{method}\nseed {seed}: pending", ha="center", va="center")
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"best-{garment}.png", dpi=140)
        plt.close(fig)
    report = f"""# AdvTiles 3-seed 추가 학습 비교

완료 **{count}/9 runs**. seed 42는 기존 완료 실행을 재사용하며 seed 43·44는 새 실행이다.

## 범위와 해석

기존 전체 거리 best 및 기존 교배 best를 고정한 **추가 학습 단계의 seed 반복**이다. 부모 전문가·최초 전체 거리·최초 교배 학습을 seed마다 다시 수행한 end-to-end 반복은 아니다.
학습 seed는 42/43/44, validation/Test seed는 모든 실행에서 271828/314159로 고정한다. 각 실행은 추가 200 epoch, batch 32, 새 AdamW, 선택 lr .01, 형태 lr .001, temperature 2→.1이며 초기 epoch 0도 validation best 후보에 포함한다.
같은 seed의 공동 학습이 먼저 완료된 뒤 해당 실행을 참조해 선택 전용의 초기 state·매 batch 입력 순서·temperature 일치를 검증한다.

## 전체·거리별 평균과 변동

{chr(10).join(table)}

표본 SD는 학습 seed 간 변동이며 이미지별 표준오차·95% 신뢰구간이 아니다. n=1은 SD를 계산하지 않는다. 완료 seed 수가 다르면 중간 평균을 확정 비교로 해석하지 않는다.

![거리별 평균과 SD](distance-mean-sd.png)

## 같은 seed의 효과 차이

{chr(10).join(diff_lines)}

## 각 실행 best와 last

{chr(10).join(individuals)}

Test 최고 seed를 골라 결론 내리지 않고 3개 seed를 모두 보고한다. 각 실행의 best는 validation score 최소로 선택했다. 한 데이터·렌더러·탐지기 환경의 3회 반복만으로 SOTA나 일반적 유의성을 주장하지 않는다.

![상의 best](best-shirt.png)

![하의 best](best-trousers.png)

[원수치·해시·검증](aggregate.json) · [CSV](results.csv)
"""
    (out / "comparison.md").write_text(report, encoding="utf-8")
    return {"completed_runs": count, "paired_differences_pp": differences}
