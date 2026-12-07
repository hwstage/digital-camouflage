"""Paired source-cluster bootstrap; training seeds remain fixed, not IID rows."""

from pathlib import Path
import argparse
import json
import numpy as np

from .config import file_sha256, project_root, save_json
from .advtiles_seed_report import METHODS, SEEDS, run_name

DISTANCES = ["overall", "3.0", "4.5", "6.0", "7.5", "9.0"]


def cluster_bootstrap(numerators, denominators, *, repeats=10000, seed=20261120):
    """Arrays [source, metric]; resample whole sources with paired weights."""
    num, den = np.asarray(numerators, float), np.asarray(denominators, float)
    if num.shape != den.shape or num.ndim != 2 or len(num) < 2:
        raise ValueError("Expected matched source x metric arrays with >=2 sources")
    if np.any(den < 0) or np.any(den.sum(0) <= 0):
        raise ValueError("Invalid/empty clean denominator")
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, repeats, 100):
        weights = rng.multinomial(
            len(num), np.full(len(num), 1 / len(num)), size=min(100, repeats - start)
        )
        ds = weights @ den
        ns = weights @ num
        draws.append(np.divide(100 * ns, ds, out=np.full_like(ns, np.nan), where=ds > 0))
    draws = np.concatenate(draws)
    return {
        "point_pp": (100 * num.sum(0) / den.sum(0)).tolist(),
        "ci95_percentile_pp": np.nanquantile(draws, [0.025, 0.975], axis=0).T.tolist(),
        "valid_draws": np.isfinite(draws).sum(0).tolist(),
        "repeats": repeats,
        "bootstrap_seed": seed,
    }


def paired_arrays(first, second, source_by_path):
    if len(first) != len(second):
        raise ValueError("Unpaired row count")
    sources = sorted(set(source_by_path.values()))
    index = {value: i for i, value in enumerate(sources)}
    num = np.zeros((len(sources), 6))
    den = np.zeros_like(num)
    wins, losses = np.zeros_like(num), np.zeros_like(num)
    for a, b in zip(first, second):
        for key in ("image", "distance_m", "gt", "clean_detected", "clean_predictions"):
            if a[key] != b[key]:
                raise ValueError(f"Unpaired observation: {key}")
        i = index[source_by_path[a["image"]]]
        j = DISTANCES.index(str(float(a["distance_m"])))
        if a["clean_detected"]:
            delta = int(b["patched_detected"]) - int(a["patched_detected"])
            for col in (0, j):
                den[i, col] += 1
                num[i, col] += delta
                wins[i, col] += delta > 0
                losses[i, col] += delta < 0
    return sources, num, den, wins, losses


def analyze(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        (root / "data/processed/advtiles-backgrounds-v2/manifest.json").read_text()
    )
    source_map = {str(root / r["path"]): r["source_sha256"] for r in manifest["test"]}
    all_rows, hashes = {}, {}
    for method in METHODS:
        for seed in SEEDS:
            condition = "joint_best" if method == "joint" else "continued_best"
            path = root / "outputs" / run_name(method, seed) / f"test_{condition}/metrics.json"
            all_rows[method, seed] = json.loads(path.read_text())["rows"]
            hashes[str(path)] = file_sha256(path)
    results = {}
    for reference in ("selection_continue", "baseline_restart"):
        nums, dens, wins, losses, per_seed = [], [], [], [], {}
        for seed in SEEDS:
            sources, num, den, win, loss = paired_arrays(
                all_rows["joint", seed], all_rows[reference, seed], source_map
            )
            nums.append(num)
            dens.append(den)
            wins.append(win)
            losses.append(loss)
            per_seed[str(seed)] = cluster_bootstrap(num, den)
        if not all(np.array_equal(dens[0], d) for d in dens):
            raise ValueError("Clean denominator differs by training seed")
        average = np.mean(nums, axis=0)
        result = cluster_bootstrap(average, dens[0])
        result.update(
            per_seed=per_seed,
            sources=len(sources),
            wins_per_seed=[x.sum(0).astype(int).tolist() for x in wins],
            losses_per_seed=[x.sum(0).astype(int).tolist() for x in losses],
            source_contributions=[
                {"source_sha256": s, "mean_net_wins": float(n[0]), "clean_detected": int(d[0])}
                for s, n, d in zip(sources, average, dens[0])
            ],
        )
        results["joint_minus_" + reference] = result
    result = {
        "scope": "paired source-cluster percentile CI conditional on these three trained seeds; not end-to-end seed CI",
        "distances": DISTANCES,
        "results": results,
        "input_sha256": hashes,
    }
    save_json(output / "cluster-bootstrap.json", result)
    lines = [
        "# 기존 Test: 원본 배경 단위 대응 bootstrap",
        "",
        "원본 배경의 모든 조명·거리 관측을 한 묶음으로 재표집했다. 동일 재표집을 두 방법과 세 seed에 적용했다. 10,000회 percentile 95% 구간이며, 고정된 세 학습 seed에 조건부인 배경 표본 변동이다. 미래 학습 seed의 변동이나 SOTA를 검증하는 구간이 아니다.",
        "",
        "| 비교 | 거리 | 평균 차이 (%p) | 95% 구간 (%p) |",
        "|---|---|---:|---:|",
    ]
    for name, r in results.items():
        for d, point, interval in zip(DISTANCES, r["point_pp"], r["ci95_percentile_pp"]):
            lines.append(
                f"| {name} | {d} | {point:+.3f} | [{interval[0]:+.3f}, {interval[1]:+.3f}] |"
            )
    (output / "cluster-bootstrap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: {"overall_pp": v["point_pp"][0], "ci95": v["ci95_percentile_pp"][0]}
                for k, v in results.items()
            }
        )
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    analyze(project_root(), args.output)
