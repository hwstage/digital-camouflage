"""Write the paired Test comparison automatically after joint fine-tuning."""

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
    epochs = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (out / "validation.jsonl").read_text().splitlines()]
    names = {
        "baseline_original": "기존 전체 거리 모델",
        "crossover_original": "기존 교배 패턴",
        "joint_best": "공동 학습 validation best",
        "joint_last": "공동 학습 최종 epoch",
    }
    distances = ["3.0", "4.5", "6.0", "7.5", "9.0"]
    rows = [
        "| 조건 | 전체 ASR | 3m | 4.5m | 6m | 7.5m | 9m |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in names.items():
        value = tests[key]
        if value["count"] != 6080 or value["clean_detected"] != 4792:
            raise ValueError("Unexpected Test sample count/clean denominator")
        values = [value["clean_conditioned_asr"]] + [
            value["by_distance"][d]["clean_conditioned_asr"] for d in distances
        ]
        rows.append("| " + name + " | " + " | ".join(f"{v * 100:.2f}%" for v in values) + " |")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot([r["epoch"] for r in epochs], [r["mean_detection_per_image"] for r in epochs])
    axes[0].set(title="Training detection loss / image", xlabel="Additional epoch")
    axes[1].plot(
        [r["epoch"] for r in validation], [r["mean_selected_score"] for r in validation], "o-"
    )
    axes[1].axvline(summary["best_epoch"], color="red", linestyle="--")
    axes[1].set(title="Validation score (lower better)", xlabel="Additional epoch")
    for key, label in [
        ("baseline_original", "Full-distance"),
        ("crossover_original", "Frozen crossover"),
        ("joint_best", "Joint best"),
    ]:
        axes[2].plot(
            list(map(float, distances)),
            [tests[key]["by_distance"][d]["clean_conditioned_asr"] * 100 for d in distances],
            "o-",
            label=label,
        )
    axes[2].set(title="Paired Test ASR (higher better)", xlabel="Distance (m)", ylabel="ASR (%)")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "comparison-curves.png", dpi=150)
    plt.close(fig)

    selected = [0, summary["best_epoch"], summary["epoch"]]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for col, (epoch, title) in enumerate(
        zip(selected, ["Initial crossover", "Validation best", "Last epoch"])
    ):
        for row, garment in enumerate(["Shirt", "Trousers"]):
            axes[row, col].imshow(Image.open(out / f"patterns/texture_{row}_{epoch:04d}.png"))
            axes[row, col].set_title(f"{garment} | {title} | +{epoch} epochs")
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out / "pattern-comparison.png", dpi=150)
    plt.close(fig)

    best = tests["joint_best"]["clean_conditioned_asr"]
    delta_cross = 100 * (best - tests["crossover_original"]["clean_conditioned_asr"])
    delta_base = 100 * (best - tests["baseline_original"]["clean_conditioned_asr"])
    report = f"""# AdvTiles 교배 패턴의 선택·형태 공동 학습 결과

추가 {summary["epoch"]} epoch 완료. validation best는 추가 **{summary["best_epoch"]} epoch**.
공동 학습 best Test ASR **{best * 100:.2f}%**, 기존 교배 대비 **{delta_cross:+.2f}%p**, 전체 거리 모델 대비 **{delta_base:+.2f}%p**.

## 조건

기존 교배 best epoch {config["initialization"]["epoch"]}의 selector logits와 근·중·원거리 전문가의 TileBank 파라미터를 초기값으로 사용했다.
학습 대상은 540개 선택 logit와 세 뱅크의 alpha/sharpness/frequency/beta 형태 파라미터다. RGB 4색, tile key 배치, 렌더러와 탐지기는 고정했다.
AdamW, 선택 lr {config["lr"]}, 형태 lr {config["shape_lr"]}, batch {config["batch_size"]}, seed {config["seed"]}, 3–9m 학습, temperature 2→0.1, 조기 종료 없음.
초기 텍스처의 기존 교배 결과 대비 최대 절대 오차: {config["initialization"]["max_abs_texture_error"]}.

## 동일 Test 비교

1,216 배경 × 5거리 = 6,080장. 원본에서 탐지된 4,792건 중 패턴 적용 후 탐지 실패 비율인 ASR을 비교한다. confidence/IoU 기준 각 0.5.
모든 모델의 거리·시점·배경과 clean prediction이 같다. best는 Test가 아닌 validation score 최소로 선택하며 추가 epoch 0도 후보에 포함했다.

{chr(10).join(rows)}

![학습과 평가 곡선](comparison-curves.png)

![초기·best·최종 패턴](pattern-comparison.png)

## 해석 범위

이 비교는 추가 학습한 모델과 고정된 기존 결과의 비교다. 추가 200 epoch 동안 선택만 계속 학습한 대조군은 없으므로 개선을 타일 형태 학습만의 효과라고 단정할 수 없다.
합성 3D 평가이며 학습 seed 하나다. 형태 학습 이후 근·중·원거리 출처 표시는 초기 계보를 나타내며 원래 전문가의 모양이 그대로 보존됨을 뜻하지 않는다.

무결성 검증: `{summary["checks"]}`.
[수치 원본](test-summary.json) · [실험 설정](config.json) · [학습 기록](epochs.jsonl)
"""
    (out / "comparison.md").write_text(report, encoding="utf-8")
