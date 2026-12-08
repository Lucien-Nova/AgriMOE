"""Compare frozen language backbones on shared CDDM symptom text."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from agrimoe.evaluation.formal_vlm import token_f1

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261208
LETTERS = "ABCD"
CUE = re.compile(
    r"\b(?:spots?|lesions?|patch(?:es)?|discoloration|mottl\w*|curl\w*|wilting|coating|yellow\w*|brown\w*|necrot\w*|veins?|borders?|edges?|rings?|powdery|streaks?)\b",
    re.I,
)


def evidence_from(text, names):
    """Retain observed symptom clauses and drop every clause with a named class."""
    fragments = re.split(
        r"[.!?;]\s*|,\s*(?:which\s+(?:is|are)\s+)?(?:characterized by|marked by|as evidenced by)\s+",
        text,
    )
    terms = [
        r"(?<!\w)"
        + r"[\s_\-]+".join(map(re.escape, re.split(r"[\s_\-]+", name)))
        + r"(?!\w)"
        for name in names
        if name.casefold() != "healthy"
    ]
    blocked = re.compile("|".join(terms), re.I) if terms else None
    return " ".join(
        part.strip()
        for part in fragments
        if CUE.search(part) and not (blocked and blocked.search(part))
    )


def prepare(c):
    manifest = json.loads(Path(c["manifest"]).read_text())["records"]
    source = json.loads(Path(c["annotations"]).read_text())
    classes = defaultdict(set)
    for row in source:
        plant, label = Path(row["image"]).parent.name.split(",", 1)
        classes[plant].add(label)
    wanted = {
        row["question_id"].rsplit(":", 1)[0]
        for row in manifest
        if row["task"] == "disease_identification"
    }
    conversations = {row["id"]: row for row in source if row["id"] in wanted}
    all_names = sorted(set().union(*classes.values()))
    order = sorted(
        manifest,
        key=lambda row: hashlib.sha256(
            f"{SEED}/{row['question_id']}".encode()
        ).digest(),
    )
    cases, seen, counts = [], set(), Counter()
    for row in order:
        if row["task"] != "disease_identification" or row["image_key"] in seen:
            continue
        plant, label = Path(row["image_reference"]).parent.name.split(",", 1)
        if (
            label.casefold() == "healthy"
            or len(classes[plant]) < 4
            or counts[plant, label] >= 4
        ):
            continue
        conversation = conversations[row["question_id"].rsplit(":", 1)[0]]
        if Path(conversation["image"]).name != Path(row["image_reference"]).name:
            raise ValueError("CDDM image identity differs")
        messages = conversation["conversations"]
        question, description = messages[0]["value"], messages[1]["value"]
        if not re.search(r"picture|image|photo", question, re.I):
            continue
        evidence = evidence_from(description, all_names)
        if len(evidence.split()) < 6:
            continue
        rng = random.Random(row["question_id"] + str(SEED))
        options = [label, *rng.sample(sorted(classes[plant] - {label}), 3)]
        rng.shuffle(options)
        cases.append(
            dict(
                id=row["question_id"],
                plant=plant,
                evidence=evidence,
                options=options,
                target=LETTERS[options.index(label)],
                label=label,
            )
        )
        counts[plant, label] += 1
        seen.add(row["image_key"])
        if len(cases) == c["max_cases"]:
            break
    if len(cases) < 16:
        raise ValueError(f"Too few blinded symptom cases: {len(cases)}")
    return cases


def prompt(case, choice):
    stem = f"Crop: {case['plant']}\nVisible symptoms: {case['evidence']}\nWhich disease best matches these symptoms?"
    if not choice:
        return stem + "\nReply with only the disease name."
    options = "\n".join(
        f"{letter}. {value}" for letter, value in zip(LETTERS, case["options"])
    )
    return f"{stem}\n{options}\nAnswer with a single option letter."


def run_model(path, cases, output, vicuna):
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        (LlamaForCausalLM if vicuna else Qwen2ForCausalLM)
        .from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .to("cuda:0")
        .eval()
    )
    letter_ids = [
        tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS
    ]
    if any(len(item) != 1 for item in letter_ids):
        raise ValueError("The four option letters must each encode to one token")

    def inputs(text, suffix=""):
        if vicuna:
            formatted = f"A chat between a curious user and an artificial intelligence assistant. USER: {text} ASSISTANT:{suffix}"
        else:
            formatted = (
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + suffix
            )
        return tokenizer(formatted, add_special_tokens=vicuna, return_tensors="pt").to(
            "cuda:0"
        )

    rows = []
    with output.open("x", buffering=1) as stream, torch.inference_mode():
        for case in cases:
            encoded = inputs(prompt(case, True), " ")
            logits = model(**encoded).logits[0, -1, [i[0] for i in letter_ids]]
            chosen = LETTERS[int(logits.argmax())]
            encoded = inputs(prompt(case, False))
            ids = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=24,
                pad_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(
                ids[0, encoded.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
            row = dict(
                id=case["id"],
                choice=chosen,
                answer=answer,
                correct=chosen == case["target"],
                name_token_f1=token_f1(answer, case["label"]),
            )
            stream.write(json.dumps(row) + "\n")
            rows.append(row)
    del model
    torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    root = ROOT / c["output"]
    if args.prepare_only:
        cases = prepare(c)
        root.mkdir(exist_ok=False)
        (root / "registration.json").write_bytes(args.config.read_bytes())
        (root / "private_cases.json").write_text(json.dumps(cases, indent=2))
        print(
            json.dumps(
                dict(
                    cases=len(cases),
                    crops=len({r["plant"] for r in cases}),
                    crop_disease_pairs=len({(r["plant"], r["label"]) for r in cases}),
                )
            )
        )
        return
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(
        dict(
            gpu_uuid=c["gpu"],
            min_free_bytes=28 * 1024 ** 3,
            require_no_compute_apps=False,
        )
    )
    if (root / "registration.json").read_bytes() != args.config.read_bytes():
        raise ValueError("Registration changed after case selection")
    cases = json.loads((root / "private_cases.json").read_text())
    results = {}
    for name, path in c["models"].items():
        output = root / f"private_{name}.jsonl"
        if name == "qwen_3b" and c.get("inherited_qwen_sha256"):
            if (
                hashlib.sha256(output.read_bytes()).hexdigest()
                != c["inherited_qwen_sha256"]
            ):
                raise ValueError("Inherited Qwen rows differ from the recorded digest")
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            if [row["id"] for row in rows] != [case["id"] for case in cases]:
                raise ValueError(
                    "Inherited Qwen rows differ from the matched case ledger"
                )
            results[name] = rows
            continue
        import torch

        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(27 * 1024 ** 3 / props.total_memory)
        results[name] = run_model(path, cases, output, name == "vicuna_13b")
    a, b = results["qwen_3b"], results["vicuna_13b"]
    summary = dict(
        status="COMPLETE_INTERNAL_TEXT_DIAGNOSTIC",
        samples=len(cases),
        text_evidence="CDDM same-image annotation clauses with disease names removed; no images",
        results={
            name: dict(
                disease_choice_correct=sum(row["correct"] for row in rows),
                mean_name_token_f1=sum(row["name_token_f1"] for row in rows)
                / len(rows),
            )
            for name, rows in results.items()
        },
        qwen_only_correct=sum(x["correct"] and not y["correct"] for x, y in zip(a, b)),
        vicuna_only_correct=sum(
            y["correct"] and not x["correct"] for x, y in zip(a, b)
        ),
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
