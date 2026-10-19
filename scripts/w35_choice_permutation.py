"""Semantic-preserving cyclic option permutations for Train augmentation only."""

from __future__ import annotations

from dataclasses import replace

from scripts.w35_gradient_diagnostics import choice_contract


def cyclic_choice_record(record: dict, shift: int) -> tuple[dict, dict]:
    """Move options and the Train target together, retaining visual and prompt context."""
    source = choice_contract(record)
    if isinstance(shift, bool) or not isinstance(shift, int):
        raise TypeError("Integer cyclic shift required")
    sample = record["sample"]
    letters, options = tuple(sample.valid_letters), tuple(sample.options)
    count = len(options)
    shift %= count
    order = tuple((i + shift) % count for i in range(count))
    permuted = tuple(options[i] for i in order)
    old_index = source["target_option_index"]
    new_index = order.index(old_index)
    old_block = "Options:\n" + "\n".join(f"{k}. {v}" for k, v in zip(letters, options))
    new_block = "Options:\n" + "\n".join(f"{k}. {v}" for k, v in zip(letters, permuted))
    updated = replace(
        sample, options=permuted, answer=letters[new_index],
        question=sample.question.replace(old_block, new_block, 1),
    )
    result = {**record, "sample": updated}
    choice_contract(result)
    if updated.options[new_index] != options[old_index] or updated.stage2 is not sample.stage2:
        raise RuntimeError("Option semantic identity or visual identity changed")
    return result, {
        "scope": "Train-only semantic-preserving augmentation; not inference label access",
        "shift": shift, "new_slot_to_old_slot": list(order),
        "old_target_index": old_index, "new_target_index": new_index,
        "target_option_semantics_unchanged": True,
    }
