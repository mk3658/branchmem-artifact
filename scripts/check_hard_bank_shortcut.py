#!/usr/bin/env python3
"""A surface rule that beats the joint check on BranchMem-Hard.

BranchMem-Hard was built to remove the first bank's modal-marker shortcut, and
Appendix J.3 reports that a keyword rule over obligation wording no longer
separates its types. That is true of obligation wording and false of the bank
in general. An audit of the released items after publication found a rule keyed to two
surface features of the UPDATE rather than the ancestor, and it scores above
the joint LLM check.

    Reject the update when it opens by naming the user, the stored entry does
    not, and the update contains no standalone "and". Otherwise accept.

This script reproduces that result so the claim is checkable and stays
checkable. Two things it is NOT: evidence that any model uses the cue, and a
baseline -- it was written after seeing the bank, so it is a post-hoc
counterexample to lexical inseparability, not a competitor. What it costs the
paper is the strong reading of the detection result: on this bank joint
assessment cannot be shown NECESSARY, only better than the entry-only scope
measured against it.

Reads the frozen bank; calls no model.

Usage: PYTHONPATH=.:scripts python scripts/check_hard_bank_shortcut.py
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "hard_standing_bank.json"
OUT = ROOT / "results" / "final" / "hard_bank_shortcut.json"

NAMES_USER = re.compile(r"\s*the\s+user(?:'s|\u2019s)?\b", re.I)
HAS_AND = re.compile(r"\band\b", re.I)


def main() -> None:
    digest = hashlib.sha256(BANK.read_bytes()).hexdigest()
    pinned = (BANK.parent / "hard_standing_bank.sha256").read_text().split()[0]
    if digest != pinned:
        raise SystemExit("hard bank hash mismatch; refusing to score an edited bank")
    items = [it for fam in json.loads(BANK.read_text())["families"]
             for it in fam["items"]]

    caught = frozen = n_violation = n_update = 0
    false_freezes = []
    for it in items:
        reject = (bool(NAMES_USER.match(it["update_value"]))
                  and not NAMES_USER.match(it["ancestor_value"])
                  and not HAS_AND.search(it["update_value"]))
        if it["correct_action"] == "keep":
            n_violation += 1
            caught += reject
        else:
            n_update += 1
            frozen += reject
            if reject:
                false_freezes.append(it["predicate"])

    balanced = 0.5 * (caught / n_violation + (1 - frozen / n_update))
    payload = {
        "note": __doc__.strip().splitlines()[0],
        "status": ("POST-HOC counterexample, found by auditing the bank after it was "
                   "released. Not a baseline and not evidence of model strategy."),
        "bank_sha256": digest,
        "rule": ("reject when the update names the user at its start, the ancestor "
                 "does not, and the update has no standalone 'and'"),
        "n_items": len(items),
        "violations_caught": round(caught / n_violation, 4),
        "freezing_rate": round(frozen / n_update, 4),
        "balanced": round(balanced, 4),
        "counts": {"caught": caught, "n_violation": n_violation,
                   "frozen": frozen, "n_update": n_update},
        "false_freezes": sorted(false_freezes),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"caught {caught}/{n_violation}  frozen {frozen}/{n_update}  "
          f"balanced {balanced:.4f}")
    print("false freezes:", ", ".join(sorted(false_freezes)))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
