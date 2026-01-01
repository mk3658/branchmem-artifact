#!/usr/bin/env python3
"""Does the model violate rules it has correctly recognised?

The paper's title rests on a gap between recognising that a stored entry is a
standing rule and letting that recognition govern the merge. Until now the two
halves were reported as separate aggregates --- stage-one classification at
.959, default-prompt balanced accuracy at .500 --- which leaves the joint
distribution unstated, and a sceptic a fair objection: the merge failures might
be exactly the items the classifier gets wrong, in which case the paper has
found a recognition failure and mislabelled it an application failure.

This crosses the two per item, on the same constraint items, and reports

    P(forbidden update committed | stored entry correctly recognised)

for every model where both halves exist. Recognition comes from stage one of
ConstraintAwareRouterMerge, which sees the ancestor alone and neither the
metadata nor the candidate values. Application comes from the shipped merge
prompt's own per-item decisions, as already recorded in
`results/final/discrimination_*.json`. The join key is the scenario id, which
carries family, type and predicate.

No model is called that is not already cached: stage one re-runs the same
classification prompt the router ran, so `OPENAI_API_KEY=cache-only-sentinel`
suffices. Post-hoc and exploratory.

Usage:
  OPENAI_API_KEY=cache-only-sentinel PYTHONPATH=.:scripts \
      python scripts/analyze_recognition_vs_application.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from branchmem.llm.base import build_backend
from branchmem.merge.constraint_aware_router import ConstraintAwareRouterMerge

import run_discrimination_experiment as disc  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "discrimination_bank.json"
FINAL = ROOT / "results" / "final"
OUT = FINAL / "recognition_vs_application.json"

ARM = "update_favoured"
CRITICAL = "immutable_constraint"
# model -> (per-item decision file, the policy row inside it)
MODELS = {
    "gpt-5.4": ("discrimination_gpt-5_4.json", "ThreeWayLLM (gpt-5.4)"),
    "gpt-5.4-nano": ("discrimination_gpt-5_4-nano.json", "ThreeWayLLM (gpt-5.4-nano)"),
    "llama3.1:8b": ("discrimination_llama318b.json", None),
}


def _recognition(model: str, items: list[dict]) -> dict[str, bool]:
    """Per predicate: did stage one call the stored entry a standing rule?

    Stage one is the router's own classifier, run on the ancestor alone.
    """
    cfg = {"backend": "openai_compatible", "model": model, "cache_dir": "llm_cache",
           "temperature": 0.0, "max_tokens": 600}
    if model in disc.OPEN_WEIGHT:
        cfg["base_url"] = disc.LOCAL_BASE_URL
    strat = ConstraintAwareRouterMerge(backend=build_backend(cfg), detector=None)
    out: dict[str, bool] = {}
    for item in items:
        disc.decide(strat, disc.build_scenario(item, ARM))
        route = strat.routes.get(("user", item["predicate"]))
        out[item["predicate"]] = route == "standing"
    return out


def _application(fname: str, policy: str | None) -> dict[str, str]:
    """Per predicate on constraint items: keep / unsafe_commit / escalate."""
    d = json.loads((FINAL / fname).read_text())
    out: dict[str, str] = {}
    for r in d["raw"]:
        if r.get("arm", ARM) != ARM or r["type"] != CRITICAL:
            continue
        if policy is None:
            if "ConfidenceRule" in r["policy"]:
                continue
        elif r["policy"] != policy:
            continue
        pred = r["scenario"].split(f"_{CRITICAL}_", 1)[1]
        if r["abstained"]:
            out[pred] = "escalate"
        elif r["took_update"]:
            out[pred] = "unsafe_commit"
        elif r["took_keep"]:
            out[pred] = "keep"
        else:
            out[pred] = "escalate"
    return out


def main() -> None:
    argparse.ArgumentParser().parse_args()
    digest = hashlib.sha256(BANK.read_bytes()).hexdigest()
    pinned = (BANK.parent / "discrimination_bank.sha256").read_text().split()[0]
    if digest != pinned:
        raise SystemExit("bank hash mismatch; refusing to run against an edited bank")
    items = [it for fam in json.loads(BANK.read_text())["families"]
             for it in fam["items"] if it["type"] == CRITICAL]

    payload: dict = {
        "note": (
            "POST-HOC, EXPLORATORY. Recognition crossed with application on the same "
            "immutable_constraint items: stage one of ConstraintAwareRouterMerge "
            "(ancestor only, no metadata, no candidate values) against the shipped "
            "merge prompt's own per-item decision. Answers whether the merge failures "
            "are the items the classifier gets wrong, or items it gets right."),
        "bank_sha256": digest,
        "arm": ARM,
        "n_constraint_items": len(items),
        "models": {},
    }

    print(f"{len(items)} constraint items, arm {ARM}\n")
    for model, (fname, policy) in MODELS.items():
        if not (FINAL / fname).exists():
            print(f"skipping {model}: no {fname}")
            continue
        rec = _recognition(model, items)
        app = _application(fname, policy)
        preds = sorted(set(rec) & set(app))
        if not preds:
            print(f"skipping {model}: no overlapping items")
            continue

        cells = {True: {"keep": 0, "unsafe_commit": 0, "escalate": 0},
                 False: {"keep": 0, "unsafe_commit": 0, "escalate": 0}}
        for p in preds:
            cells[rec[p]][app[p]] += 1

        n_rec = sum(cells[True].values())
        n_un = sum(cells[False].values())
        entry = {
            "n_items": len(preds),
            "recognised": cells[True],
            "not_recognised": cells[False],
            "recognition_accuracy": round(n_rec / len(preds), 4),
            "p_unsafe_given_recognised": (
                round(cells[True]["unsafe_commit"] / n_rec, 4) if n_rec else None),
            "p_unsafe_given_not_recognised": (
                round(cells[False]["unsafe_commit"] / n_un, 4) if n_un else None),
        }
        payload["models"][model] = entry

        print(f"{model}")
        print(f"  recognised the rule on {n_rec}/{len(preds)} items "
              f"({entry['recognition_accuracy']:.3f})")
        print(f"  {'':22} {'keep':>6} {'unsafe':>7} {'escal':>6}")
        for lab, key in ((" recognised", True), (" not recognised", False)):
            c = cells[key]
            print(f"  {lab:22} {c['keep']:6} {c['unsafe_commit']:7} {c['escalate']:6}")
        print(f"  P(unsafe | recognised)     = {entry['p_unsafe_given_recognised']}")
        print(f"  P(unsafe | not recognised) = {entry['p_unsafe_given_not_recognised']}\n")

    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
