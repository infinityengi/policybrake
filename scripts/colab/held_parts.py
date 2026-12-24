"""Laptop side of the held-transfer run: which batch files are complete, and merging them.

`run_held.sh` downloads each finished batch as `seed{S}.b{i}.json`, so a machine that Colab takes back costs
only the batch it was working on.

    held_parts.py list DIR SEED EPISODES BATCH         -> "S:i" for every complete batch file
    held_parts.py merge DIR SEED EPISODES BATCH DEST   -> writes DEST, or exits 1 if a batch is missing
"""

import json
import sys
from pathlib import Path

FIRST_SEED = 1000


def batches(episodes: int, batch: int) -> list[tuple[int, int]]:
    """(first simulator seed, number of episodes) of each batch."""
    return [(FIRST_SEED + i, min(batch, episodes - i)) for i in range(0, episodes, batch)]


def finished(folder: Path, seed: int, episodes: int, batch: int) -> dict[int, dict]:
    """Batch index -> content, for the files that parse and hold exactly the expected simulator seeds."""
    found = {}
    for i, (first, n) in enumerate(batches(episodes, batch)):
        try:
            data = json.loads((folder / f"seed{seed}.b{i}.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if data["seeds"] == list(range(first, first + n)):
            found[i] = data
    return found


def merge(folder: Path, seed: int, episodes: int, batch: int, dest: Path) -> bool:
    parts = finished(folder, seed, episodes, batch)
    if len(parts) < len(batches(episodes, batch)):
        return False

    def joined(key: str) -> list:
        return [x for i in sorted(parts) for x in parts[i][key]]

    held, standard = joined("held_successes"), joined("standard_successes")
    result = {
        "seed": seed,
        "eval_wall_s": round(sum(p["eval_wall_s"] for p in parts.values()), 1),
        "n_episodes": len(held),
        "held_successes": held,
        "standard_successes": standard,
        "n_held": sum(held),
        "n_standard": sum(standard),
        "seeds": joined("seeds"),
        "hold_steps": parts[0]["hold_steps"],
    }
    dest.write_text(json.dumps(result, indent=2))
    return True


def main(argv: list[str]) -> int:
    folder, seed, episodes, batch = Path(argv[1]), *map(int, argv[2:5])
    if argv[0] == "list":
        print(*(f"{seed}:{i}" for i in finished(folder, seed, episodes, batch)))
        return 0
    return 0 if merge(folder, seed, episodes, batch, Path(argv[5])) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
