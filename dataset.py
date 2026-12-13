"""Build a deterministic, crossed product by wording dataset from prompts.txt."""
import csv
from pathlib import Path

DIR = Path(__file__).resolve().parent / "data"
LABELS = ["availability", "home_trial", "delivery_status", "exchange", "return_pickup", "refund_status"]
ITEMS = {
    "seen": ["shirt", "dress", "jacket", "kurta", "sari", "skirt", "hoodie", "blazer"],
    "new": ["turtleneck", "lehenga", "cardigan", "sweatshirt", "raincoat", "jumpsuit", "crop top", "waistcoat"],
}
SPLITS = {
    (0, "seen"): "train",
    (0, "new"): "new_item",
    (1, "seen"): "new_wording",
    (1, "new"): "both_new",
}


def dataset():
    rows = []
    all_prompts = (DIR / "prompts.txt").read_text(encoding="utf-8").strip().split("\n\n")
    if len(all_prompts) != len(LABELS):
        raise ValueError("Expect one block per intent.")
    for label, section in zip(LABELS, all_prompts, strict=True):
        name, body = section.split("\n", 1)
        assert name == f"[{label}]"
        groups = body.split("\n---\n")
        assert len(groups) == 2
        for novel, group in enumerate(groups):
            prompts = group.splitlines()
            assert len(prompts) == len(set(prompts)) == 12
            for index, template in enumerate(prompts):
                assert template.count("{item}") == 1
                family = f"{label}.{novel}.{index:02}"
                for item_set, names in ITEMS.items():
                    for item in names:
                        rows.append(dict(split=SPLITS[novel, item_set], label=label,
                                         family=family, item=item, text=template.format(item=item)))

    assert len(rows) == len({r["text"].lower() for r in rows}) == 2304
    for split in SPLITS.values():
        assert sum(r["split"] == split for r in rows) == 576
    assert set(ITEMS["seen"]).isdisjoint(ITEMS["new"])
    return rows


if __name__ == "__main__":
    rows = dataset()
    with (DIR / "requests.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic requests")
