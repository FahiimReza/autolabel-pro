from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np


def split_by_group(
    images: Sequence[Dict],
    train_ratio: float = 0.85,
    gold_group_ids: Set[str] | None = None,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split image records into (train, val) strictly by group_id so no sequence,
    video, or scene leaks across splits. Excludes any group present in gold_group_ids.
    """
    excluded = gold_group_ids or set()
    by_group: Dict[str, List[Dict]] = defaultdict(list)

    for img in images:
        gid = str(img["group_id"])
        if gid in excluded:
            continue
        by_group[gid].append(img)

    groups = sorted(by_group.keys())
    if not groups:
        return [], []
    if len(groups) == 1:
        return list(by_group[groups[0]]), []

    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    total_imgs = sum(len(by_group[g]) for g in groups)
    target_train = int(round(total_imgs * train_ratio))

    train_imgs: List[Dict] = []
    val_imgs: List[Dict] = []

    for idx, gid in enumerate(groups):
        group_items = by_group[gid]
        if idx == len(groups) - 1 and not val_imgs:
            val_imgs.extend(group_items)
        elif len(train_imgs) < target_train:
            train_imgs.extend(group_items)
        else:
            val_imgs.extend(group_items)

    return train_imgs, val_imgs
