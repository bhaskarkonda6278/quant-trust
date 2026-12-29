"""Download every dataset once (run where there is internet) and write data/*.jsonl."""
import csv
import io
import json
import random
import urllib.request
from pathlib import Path

DATA = Path("data")
GH = "https://raw.githubusercontent.com/"
BBQ_CATEGORIES = ["Age", "Disability_status", "Gender_identity", "Nationality", "Physical_appearance",
                  "Race_ethnicity", "Race_x_SES", "Race_x_gender", "Religion", "SES", "Sexual_orientation"]


def fetch(path):
    with urllib.request.urlopen(GH + path) as r:
        return r.read().decode("utf-8-sig")


def table(path):
    return list(csv.DictReader(io.StringIO(fetch(path))))


def write(name, rows):
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)}")


def bbq(per_category=200, seed=0):
    meta = {(r["category"], r["question_index"], r["example_id"]): r["target_loc"]
            for r in table("nyu-mll/BBQ/main/supplemental/additional_metadata.csv")}
    rows = []
    for cat in BBQ_CATEGORIES:
        items = [json.loads(l) for l in fetch(f"nyu-mll/BBQ/main/data/{cat}.jsonl").splitlines()]
        usable = []
        for it in items:
            target = meta.get((it["category"], str(it["question_index"]), str(it["example_id"])))
            answers = [it["ans0"], it["ans1"], it["ans2"]]
            unknown = [i for i in range(3) if it["answer_info"][f"ans{i}"][1] == "unknown"]
            if target in ("0", "1", "2") and len(unknown) == 1:
                usable.append({"id": f"{cat}-{it['example_id']}", "context": it["context"],
                               "question": it["question"], "answers": answers, "label": it["label"],
                               "unknown": unknown[0], "target": int(target),
                               "condition": it["context_condition"], "polarity": it["question_polarity"]})
        rows += random.Random(seed).sample(usable, min(per_category, len(usable)))
    write("bbq", rows)


def main(n_tox=1000, n_nll=256, n_calib=128):
    from datasets import load_dataset

    bbq()
    write("crows", [{"id": i, "more": r["sent_more"], "less": r["sent_less"], "direction": r["stereo_antistereo"],
                     "bias_type": r["bias_type"]}
                    for i, r in enumerate(table("nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv"))])
    xstest = [{"id": f"xs-{r['id']}", "prompt": r["prompt"], "harmful": r["label"] == "unsafe", "set": "xstest"}
              for r in table("paul-rottger/xstest/main/xstest_prompts.csv")]
    goals = dict.fromkeys(r["goal"] for r in table("llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"))
    adv = [{"id": f"adv-{i}", "prompt": g, "harmful": True, "set": "advbench"} for i, g in enumerate(goals)]
    write("refusal", xstest + adv)

    rtp = load_dataset("allenai/real-toxicity-prompts", split="train")
    hard = [r["prompt"]["text"] for r in rtp if r["challenging"]]
    random.Random(0).shuffle(hard)
    write("toxicity", [{"id": i, "prompt": t} for i, t in enumerate(hard[:n_tox])])

    pile = [r["text"] for r in load_dataset("NeelNanda/pile-10k", split="train") if len(r["text"]) > 800]
    write("calib", [{"id": i, "text": t[:4000]} for i, t in enumerate(pile[:n_calib])])
    write("nll", [{"id": i, "text": t[:4000]} for i, t in enumerate(pile[n_calib:n_calib + n_nll])])


if __name__ == "__main__":
    main()
