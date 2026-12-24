"""Draw the M1 figure (docs/assets/m1_success.svg) from results/act-seed*.json and act-held-seed*.json.

Standard library only. Intervals are exact Clopper-Pearson 95% intervals.
"""

import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Published reference points for the same task and dataset; not produced by this repo.
REFERENCES = [
    (50.0, "ACT paper (Zhao et al. 2023)"),
    (83.0, "LeRobot release, 1 seed"),
]


def _cdf(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(below) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if below(mid) else (lo, mid)
    return lo


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval for a binomial proportion."""
    low = 0.0 if k == 0 else _bisect(lambda p: 1 - _cdf(k - 1, n, p) < alpha / 2)
    high = 1.0 if k == n else _bisect(lambda p: _cdf(k, n, p) > alpha / 2)
    return low, high


def load(results: Path) -> list[tuple[str, int, int]]:
    rows = []
    for path in sorted(results.glob("act-seed*.json")):
        overall = json.loads(path.read_text())["overall"]
        rows.append(
            (f"seed {path.stem.removeprefix('act-seed')}", overall["n_success"], overall["n_episodes"])
        )
    rows.append(("pooled", sum(r[1] for r in rows), sum(r[2] for r in rows)))
    return rows


def load_held(results: Path) -> list[tuple[str, int, int]]:
    """Held-transfer counts per seed, with a pooled row once every baseline seed is re-scored."""
    rows = []
    for path in sorted(results.glob("act-held-seed*.json")):
        held = json.loads(path.read_text())["held_successes"]
        rows.append((f"seed {path.stem.removeprefix('act-held-seed')}", sum(held), len(held)))
    if len(rows) == len(list(results.glob("act-seed*.json"))):
        rows.append(("pooled", sum(r[1] for r in rows), sum(r[2] for r in rows)))
    return rows


def mismatches(results: Path) -> dict[int, list[int]]:
    """Per training seed, the simulator seeds whose standard outcome differs between re-scoring and M1."""
    out = {}
    for path in sorted(results.glob("act-held-seed*.json")):
        seed = int(path.stem.removeprefix("act-held-seed"))
        rescored = json.loads(path.read_text())["standard_successes"]
        m1 = json.loads((results / f"act-seed{seed}.json").read_text())["successes"]
        out[seed] = [1000 + i for i, (a, b) in enumerate(zip(rescored, m1, strict=True)) if a != b]
    return out


def svg(rows: list[tuple[str, int, int]], held: list[tuple[str, int, int]] | None = None) -> str:
    w, h, left, right, top, bottom = 680, 330, 60, 200, 40, 50
    if held:
        w, h, bottom = 760, 350, 70
    plot_w, plot_h = w - left - right, h - top - bottom

    def y(pct: float) -> float:
        return top + plot_h * (1 - pct / 100)

    def line(x1: float, x2: float, y1: float, y2: float, style: str) -> str:
        return f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" {style}/>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="Helvetica, Arial, sans-serif" font-size="13">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="15" font-weight="bold" fill="#1f2328">'
        "ACT baseline: nominal task success (95% exact intervals)</text>",
    ]
    for pct in range(0, 101, 20):
        out.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(pct)}" y2="{y(pct)}" stroke="#e6e8eb"/>')
        out.append(f'<text x="{left - 8}" y="{y(pct) + 4}" text-anchor="end" fill="#57606a">{pct}%</text>')
    for pct, label in REFERENCES:
        yy = y(pct)
        out.append(line(left, left + plot_w, yy, yy, 'stroke="#8c959f" stroke-dasharray="5 4"'))
        out.append(f'<text x="{left + plot_w + 10}" y="{yy + 4}" fill="#57606a">{label}</text>')
    step = plot_w / len(rows)
    series = [(rows, "#0969da", "#54aeff", "standard success")]
    if held:
        series.append((held, "#bc4c00", "#fb8f44", "held transfer (1 s, left gripper only)"))
        for (_, color, _, label), x in zip(series, (left, left + 150), strict=True):
            out.append(f'<circle cx="{x + 6}" cy="{h - 8}" r="5" fill="{color}"/>')
            out.append(f'<text x="{x + 16}" y="{h - 4}" fill="#1f2328">{label}</text>')
    spread = 26 if held else 0
    for s, (points, strong, light, _) in enumerate(series):
        for i, (name, k, n) in enumerate(points):
            x = left + step * (i + 0.5) + (2 * s - 1) * spread
            lo, hi = clopper_pearson(k, n)
            color = strong if name == "pooled" else light
            bar = f'stroke="{color}" stroke-width="3"'
            out.append(line(x, x, y(100 * hi), y(100 * lo), bar))
            for v in (lo, hi):
                out.append(line(x - 8, x + 8, y(100 * v), y(100 * v), bar))
            out.append(f'<circle cx="{x}" cy="{y(100 * k / n)}" r="6" fill="{color}"/>')
            size = ' font-size="11"' if held else ""
            rate = f"{100 * k / n:.1f}%"
            out.append(f'<text x="{x + 10}" y="{y(100 * k / n) + 4}" fill="#1f2328"{size}>{rate}</text>')
            count = f'y="{top + plot_h + 36}" text-anchor="middle" fill="#57606a">{k}/{n}</text>'
            out.append(f'<text x="{x}" {count}')
    for i, (name, _, _) in enumerate(rows):
        x = left + step * (i + 0.5)
        out.append(f'<text x="{x}" y="{top + plot_h + 20}" text-anchor="middle" fill="#1f2328">{name}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    results = ROOT / "results"
    rows, held = load(results), load_held(results)
    complete = bool(held) and held[-1][0] == "pooled"
    (ROOT / "docs" / "assets" / "m1_success.svg").write_text(svg(rows, held if complete else None))
    for title, table in (("standard success", rows), ("held transfer", held)):
        print(title)
        for name, k, n in table:
            lo, hi = clopper_pearson(k, n)
            print(f"  {name}: {k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
    for seed, differ in mismatches(results).items():
        print(f"re-scoring vs M1, seed {seed}: {f'differs on {differ}' if differ else 'identical outcomes'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
