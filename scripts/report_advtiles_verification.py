"""Summarize verification progress and true same-seed parent chains."""

from pathlib import Path
import json
import statistics

from camouflage.config import file_sha256, save_json
from camouflage.advtiles_seed_report import run_name

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/advtiles_verification_20261120"
LABELS = {
    "baseline_restart": "전체 거리 추가 학습",
    "selection_continue": "타일 선택 추가 학습",
    "joint": "타일 선택·형태 공동 학습",
}


def report():
    state = json.loads((BASE / "state.json").read_text()) if (BASE / "state.json").exists() else {}
    lines = [
        "# AdvTiles 네 단계 추가 검증",
        "",
        f"큐 상태: `{state.get('phase', 'preparing')}`. 기준 날짜: 2026-11-20 KST.",
        "",
        "1. 원본 배경 단위 대응 bootstrap.",
        "2. 이전 AdvTiles 분할에서 제외된 INRIA 원본 304장 × 동일 IC-Light 4조건. 새로운 데이터셋이 아닌 같은 데이터셋의 새로운 원본 장면이다.",
        "3. 기존 Test에서 YOLOv5m v7 및 Faster R-CNN ResNet50-FPN-v2 평가. 입력/내부 크기 416, confidence/IoU 0.5. 각 탐지기의 clean 분모를 별도 계산.",
        "4. seed 42 전체 과정 재사용, seed 43/44는 전체·근·중·원거리 부모 각 800 epoch부터 재학습. 선택 조합 200 후 공동/선택 추가/기준 추가 각각 200. 기존 부모 선택 규칙 min_delta=.001을 유지한다.",
        "",
        "학습·새 데이터 평가 결과로 프로토콜이나 best를 다시 선택하지 않는다. 평가에서는 원래 validation best를 고정한다.",
        "",
        "## 1. 기존 Test 배경 단위 신뢰구간",
        "",
        "[대응 bootstrap 상세](statistics/cluster-bootstrap.md)",
        "",
    ]
    stats = json.loads((BASE / "statistics/cluster-bootstrap.json").read_text())
    for key, result in stats["results"].items():
        lo, hi = result["ci95_percentile_pp"][0]
        lines.append(
            f"- {key}: {result['point_pp'][0]:+.3f}%p, 배경 bootstrap 95% [{lo:+.3f}, {hi:+.3f}]%p."
        )
    lines += [
        "",
        "이 구간은 고정된 세 학습 seed에 조건부인 배경 표본 변동이며 end-to-end seed 신뢰구간이 아니다.",
        "",
        "## 2–3. 배경·탐지기 일반화",
        "",
        "| 평가 | 완료 모델 | 상태 |",
        "|---|---:|---|",
    ]
    for folder in (
        sorted((BASE / "evaluations").glob("*/*")) if (BASE / "evaluations").exists() else []
    ):
        summary_path = folder / "summary.json"
        if summary_path.exists():
            value = json.loads(summary_path.read_text())
            link = (folder / "comparison.md").relative_to(BASE).as_posix()
            lines.append(
                f"| [{folder.parent.name}/{folder.name}]({link}) | {len(value['records'])} | {'완료' if value['complete'] else '진행 중'} |"
            )
    lines += [
        "",
        "## 4. 부모부터 동일 seed로 반복",
        "",
        "| 방법 | seed | 상태 | best epoch | Test ASR |",
        "|---|---:|---|---:|---:|",
    ]
    records = {method: {} for method in LABELS}
    for method in LABELS:
        for seed in (42, 43, 44):
            name = run_name(method, 42) if seed == 42 else f"advtiles_e2e_s{seed}_{method}_20261120"
            folder = ROOT / "outputs" / name
            status = (
                json.loads((folder / "status.json").read_text())
                if (folder / "status.json").exists()
                else {}
            )
            if status.get("status") != "completed":
                lines.append(
                    f"| {LABELS[method]} | {seed} | {status.get('status', '대기')} | — | — |"
                )
                continue
            summary = json.loads((folder / "summary.json").read_text())
            config = json.loads((folder / "config.json").read_text())
            if config["seed"] != seed or not all(summary["checks"].values()):
                raise ValueError("End-to-end integrity failure")
            for parent in config["parents"].values():
                checkpoint = Path(parent["path"])
                parent_config = json.loads((checkpoint.parent / "config.json").read_text())
                if parent_config["seed"] != seed or file_sha256(checkpoint) != parent["sha256"]:
                    raise ValueError("Wrong-seed parent or modified parent checkpoint")
            metrics = summary["tests"]["joint_best" if method == "joint" else "continued_best"]
            records[method][str(seed)] = {
                "metrics": metrics,
                "best_epoch": status["best_epoch"],
                "run": str(folder),
                "parent_sha256": config["parents"],
            }
            lines.append(
                f"| {LABELS[method]} | {seed} | 완료 | {status['best_epoch']} | {metrics['clean_conditioned_asr'] * 100:.3f}% |"
            )
    complete = all(len(values) == 3 for values in records.values())
    aggregates = {}
    if complete:
        lines += ["", "| 방법 | 평균 ± 표본 SD |", "|---|---:|"]
        for method, values in records.items():
            arr = [r["metrics"]["clean_conditioned_asr"] * 100 for r in values.values()]
            aggregates[method] = {"mean": statistics.mean(arr), "sd": statistics.stdev(arr)}
            lines.append(
                f"| {LABELS[method]} | {statistics.mean(arr):.3f} ± {statistics.stdev(arr):.3f}% |"
            )
        for other in ("baseline_restart", "selection_continue"):
            deltas = [
                (
                    records["joint"][str(s)]["metrics"]["clean_conditioned_asr"]
                    - records[other][str(s)]["metrics"]["clean_conditioned_asr"]
                )
                * 100
                for s in (42, 43, 44)
            ]
            aggregates["joint_minus_" + other] = {
                "per_seed_pp": deltas,
                "mean_pp": statistics.mean(deltas),
                "sd_pp": statistics.stdev(deltas),
            }
            lines.append(
                f"\n- 공동 − {LABELS[other]}: {statistics.mean(deltas):+.3f}%p, 표본 SD {statistics.stdev(deltas):.3f}%p; seed별 {deltas}."
            )
    save_json(
        BASE / "end-to-end-aggregate.json",
        {"complete": complete, "records": records, "aggregates": aggregates},
    )
    lines += [
        "",
        "탐지기 출처: [Ultralytics v7.0](https://github.com/ultralytics/yolov5/releases/tag/v7.0), [Torchvision Faster R-CNN](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html).",
        "",
        "같은 데이터셋의 미사용 배경·두 추가 탐지기·세 end-to-end seed 검증이며, 실물 의복·주름·인체 자산 변화나 공통 논문 벤치마크 SOTA 검증은 포함하지 않는다.",
    ]
    (BASE / "verification-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return complete


if __name__ == "__main__":
    report()
