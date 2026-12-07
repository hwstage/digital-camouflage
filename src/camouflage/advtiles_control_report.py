"""Completed control-run comparisons, selected on validation, never on Test."""

from pathlib import Path
import json


def write_report(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out = Path(output)
    summary = json.loads((out / "summary.json").read_text())
    config = json.loads((out / "config.json").read_text())
    tests = summary["tests"]
    title = (
        "전체 거리 모델 best 재시작"
        if config["mode"] == "baseline_restart"
        else "교배 선택 전용 추가 학습"
    )
    labels = {
        "baseline_original": "기존 전체 거리 모델",
        "crossover_original": "기존 교배",
        "joint_reference": "기존 공동 학습 best",
        "continued_best": "이번 실험 validation best",
        "continued_last": "이번 실험 마지막 epoch",
    }
    distances = ["3.0", "4.5", "6.0", "7.5", "9.0"]
    rows = [
        "| 모델 | 전체 ASR | 3m | 4.5m | 6m | 7.5m | 9m |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in labels.items():
        r = tests[name]
        if r["count"] != 6080 or r["clean_detected"] != 4792:
            raise ValueError("Test counts differ")
        vals = [r["clean_conditioned_asr"]] + [
            r["by_distance"][d]["clean_conditioned_asr"] for d in distances
        ]
        rows.append("| " + label + " | " + " | ".join(f"{v * 100:.2f}%" for v in vals) + " |")
    epochs = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()]
    val = [json.loads(line) for line in (out / "validation.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot([r["epoch"] for r in epochs], [r["mean_detection_per_image"] for r in epochs])
    axes[0].set(title="Train detection loss / image", xlabel="Additional epoch")
    axes[1].plot([r["epoch"] for r in val], [r["mean_selected_score"] for r in val], "o-")
    axes[1].axvline(summary["best_epoch"], linestyle="--", color="red")
    axes[1].set(title="Validation score (lower better)", xlabel="Additional epoch")
    for name, label in [
        ("baseline_original", "Full-distance original"),
        ("crossover_original", "Crossover original"),
        ("joint_reference", "Joint best"),
        ("continued_best", "Control best"),
    ]:
        axes[2].plot(
            list(map(float, distances)),
            [tests[name]["by_distance"][d]["clean_conditioned_asr"] * 100 for d in distances],
            "o-",
            label=label,
        )
    axes[2].set(title="Paired Test ASR", xlabel="Distance (m)", ylabel="ASR (%)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "comparison-curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for col, (epoch, label) in enumerate(
        [(0, "Initial"), (summary["best_epoch"], "Validation best"), (summary["epoch"], "Last")]
    ):
        for row, garment in enumerate(["Shirt", "Trousers"]):
            axes[row, col].imshow(Image.open(out / f"patterns/texture_{row}_{epoch:04d}.png"))
            axes[row, col].set_title(f"{garment} | {label} | +{epoch}")
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out / "pattern-comparison.png", dpi=150)
    plt.close(fig)
    ref = "baseline_original" if config["mode"] == "baseline_restart" else "crossover_original"
    score = tests["continued_best"]["clean_conditioned_asr"]
    delta = 100 * (score - tests[ref]["clean_conditioned_asr"])
    gap = 100 * (tests["joint_reference"]["clean_conditioned_asr"] - score)
    text = f"""# {title} 결과

추가 {summary["epoch"]} epoch 완료. validation best는 추가 {summary["best_epoch"]} epoch.
Test ASR **{score * 100:.2f}%**, 초기 기준 대비 **{delta:+.2f}%p**. 기존 공동 학습 best − 이번 실험 best 차이는 **{gap:+.2f}%p**다.

## 조건

모드 `{config["mode"]}`. 초기 체크포인트 epoch {config["initialization"]["epoch"]}, 새 AdamW, 선택 lr {config["lr"]}, 형태 lr {config["shape_lr"]} (선택 전용 모드에서는 형태 optimizer 없음), weight decay 0.01, batch 32, seed 42, temperature 2→0.1.
전체 거리 재시작은 형태와 76-way 배치를 학습하며 원래 edge/diversity/seam 손실을 유지한다. 선택 전용은 공동 학습과 같은 초기 state를 사용하고 전문가 형태를 고정하며 3-way 선택만 학습한다.
Validation 10 epoch 간격, score 최소로 best를 선택하며 초기 epoch 0 포함. Test로 checkpoint를 선택하지 않는다.

## 동일 Test 평가

1,216 배경 × 5거리 = 6,080장, clean 탐지 4,792건을 ASR 분모로 사용. confidence/IoU 각 0.5. 조건별 동일 clean prediction 공유.

{chr(10).join(rows)}

![손실과 Test](comparison-curves.png)

![초기·best·마지막 패턴](pattern-comparison.png)

## 검증과 해석

검증 결과: `{summary["checks"]}`.
선택 전용 모드는 모든 batch의 배경 인덱스·개수·epoch·temperature가 기존 공동 학습과 같은지 전수 검사한다. 시점은 동일한 seed 수식과 변경 없는 렌더링 코드로 생성한다. 고정 형태·팔레트·배치 buffer와 기존 체크포인트의 무변경을 확인한다.
이 결과는 한 seed, 자체 합성 평가 환경의 결과다. 전체 거리 best 재시작은 800 epoch last의 연속 학습과 다르며 일반적인 수렴을 증명하지 않는다. 선택 전용 비교는 동일한 추가 200 epoch와 초기 상태에서 형태 학습 허용 여부의 효과를 평가한다.

[설정](config.json) · [Test 수치](test-summary.json) · [epoch 기록](epochs.jsonl)
"""
    (out / "comparison.md").write_text(text, encoding="utf-8")


def write_combined(root, queue):
    root, queue = Path(root), Path(queue)
    first = root / "outputs/advtiles_baseline_restart_20261119"
    second = root / "outputs/advtiles_selection_continue_20261119"
    a = json.loads((first / "summary.json").read_text())
    b = json.loads((second / "summary.json").read_text())
    conditions = [
        ("기존 전체 거리", a["tests"]["baseline_original"]),
        ("전체 거리 재시작 best", a["tests"]["continued_best"]),
        ("기존 교배", b["tests"]["crossover_original"]),
        ("선택만 추가 학습 best", b["tests"]["continued_best"]),
        ("선택·형태 공동 학습 best", b["tests"]["joint_reference"]),
    ]
    rows = [
        "| 모델 | 전체 ASR | 3m | 4.5m | 6m | 7.5m | 9m |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, r in conditions:
        vals = [r["clean_conditioned_asr"]] + [
            r["by_distance"][d]["clean_conditioned_asr"]
            for d in ["3.0", "4.5", "6.0", "7.5", "9.0"]
        ]
        rows.append("| " + label + " | " + " | ".join(f"{v * 100:.2f}%" for v in vals) + " |")
    restart = 100 * (
        a["tests"]["continued_best"]["clean_conditioned_asr"]
        - a["tests"]["baseline_original"]["clean_conditioned_asr"]
    )
    shape = 100 * (
        b["tests"]["joint_reference"]["clean_conditioned_asr"]
        - b["tests"]["continued_best"]["clean_conditioned_asr"]
    )
    (queue / "comparison.md").write_text(
        "# 보강 확인 및 효과 분리 결과\n\n"
        + f"전체 거리 재시작 개선량: **{restart:+.2f}%p**. 같은 교배 초기값·추가 200 epoch에서 공동 학습 − 선택 전용: **{shape:+.2f}%p**.\n\n"
        + "\n".join(rows)
        + "\n\n한 seed의 합성 평가 결과이며 유의성이나 SOTA를 주장하지 않는다.\n\n"
        + "[전체 거리 재시작 상세](../advtiles_baseline_restart_20261119/comparison.md) · [선택 전용 상세](../advtiles_selection_continue_20261119/comparison.md)\n",
        encoding="utf-8",
    )
