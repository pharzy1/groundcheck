"""Cut the short RAGTruth excerpts the unit tests use, verbatim, from the downloaded dataset.

Only records from RAGTruth's *train* split are used (some are in our dev-tune sample, where tuning is allowed) (the held-out test sample comes from its test
split). Each excerpt is one or two sentences, located by a regex, with its record and source id.
RAGTruth annotations: MIT License, (c) 2023 Particle Media. Source texts carry their own terms;
only the short excerpts below are stored.

Usage: python tests/fixtures/build_excerpts.py   (needs data/ragtruth/*.jsonl; see eval/data.py)
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ragtruth"
OUT = Path(__file__).with_name("ragtruth_excerpts.json")

# name: (response id, "source" | "response", regex matching exactly the excerpt)
WANT = {
    "getty_source": ("10", "source", r"Gordon Getty, 81, has a net worth of \$2\.1 billion, according to Forbes\."),
    "getty_response": ("10", "response", r"His net worth was estimated to be \$2\.1 billion\."),
    "storm_source": ("494", "source", r"About a quarter of a million Australian homes and businesses have no power after a \"once in a decade\" storm battered Sydney and nearby areas\."),
    "storm_response": ("494", "response", r"A \"once in a decade\" storm battered Sydney and surrounding areas, leaving around 450,000 homes and businesses without power\."),
    "drinking_source": ("2305", "source", r"Heavy drinking among Americans rose 17\.2 percent between 2005 and 2012, largely due to rising rates among women, according to the study by the Institute for Health Metrics and Evaluation at the University of Washington, published Thursday in the American Journal of Public Health\."),
    "drinking_response": ("2305", "response", r"A recent study conducted by the Institute for Health Metrics and Evaluation at the University of Washington has found that heavy drinking among Americans has increased by 17\.2% between 2005 and 2012\."),
    "mclean_source": ("132", "source", r"That's some rich \"American Pie\.\" The lyrics to the famed Don McLean song sold for \$1\.2 million Tuesday morning at an auction held by Christie's\."),
    "mclean_response": ("132", "response", r"The original manuscript for Don McLean's \"American Pie\" has sold at auction for \$1\.2m"),
    "titanic_source": ("131", "source", r"The sketch Jack does of his beloved is dated April 14, 1912\. The Titanic sank on April 15, 1912\."),
    "titanic_response": ("131", "response", r"April 8 is \"Rex Manning Day\" from the movie Empire Records and also the date of the Titanic's doomed voyage in 1912\."),
    "fujian_source": ("64", "source", r"Five out of six people were injured by broken glass and have been sent to the hospital for treatment, Xinhua news agency reported\."),
    "fujian_response": ("64", "response", r"An explosion at a chemical plant in China's Fujian province injured 5 people and sparked a large fire\."),
    "gaza_source": ("4242", "source", r"Will the UN be able to evacuate 1,100,000 residents\?"),
    "gaza_response": ("4242", "response", r"Israel has told the UN to evacuate 1\.1 million residents from northern Gaza within 24 hours\."),
    "duggar_source": ("5570", "source", r"Seeing Jackson sitting on a chair in one of the rented homes was shocking\. He is the youngest Duggar son and hasn’t been featured much on social media since Counting On was canceled over three years ago\."),
    "duggar_response": ("5570", "response", r"He is the youngest Duggar son and hasn't been featured much on social media since Counting On was canceled over three years ago\."),
    "frank_source": ("2", "source", r"witnesses at the camp said the sisters both had symptoms before February 7\."),
    # dev-tune records (dev is drawn from RAGTruth train), used for the dev-tune fixes:
    "epa_source": ("194", "source", r"Elias Rodriguez, an EPA spokesman, said the agency's preliminary test results \"do show that there was a presence of methyl bromide in the unit where the family was staying\.\""),
    "villa_source": ("194", "source", r"Paramedics were called to the villa, which the family was renting\."),
    "indoors_source": ("194", "source", r"The use of the pesticide is restricted in the United States because of its acute toxicity\. It's not allowed to be used indoors\."),
    "jutting_source": ("53", "source", r"A former banker, 29-year-old Briton Rurik Jutting, was charged with two counts of murder\."),
    "getty_andrew_source": ("10", "source", r"Andrew Getty, one of the heirs to billions of oil money, appears to have died of natural causes, a Los Angeles Police Department spokesman said\."),
    "ningsih_from_source": ("53", "source", r"Sumarti Ningsih was from Cilacap, in Central Java, and was the mother of a five-year-old girl\."),
    "ningsih_tourist_source": ("53", "source", r"According to the Asian Migrant Coordinating Body, Ningsih was visiting Hong Kong as a tourist and had been due to fly back to Jakarta the day after her body was found\."),
    "outlook_response": ("12305", "response", r"(?s)Sure! Here's how you can set up signatures in Outlook.*any further questions\."),
}


def main():
    resp = {r["id"]: r for r in map(json.loads, open(DATA / "response.jsonl"))}
    src = {s["source_id"]: s for s in map(json.loads, open(DATA / "source_info.jsonl"))}
    out = {}
    for name, (rid, field, pat) in WANT.items():
        r = resp[rid]
        assert r["split"] == "train", (name, r["split"])
        s = src[r["source_id"]]
        text = r["response"] if field == "response" else s["source_info"]
        m = re.search(pat, text)
        assert m, name
        out[name] = {"response_id": rid, "source_id": r["source_id"], "split": r["split"],
                     "task_type": s["task_type"], "field": field, "text": m.group(0),
                     "labels": [{"text": l["text"], "label_type": l["label_type"]} for l in r["labels"]]
                     if field == "response" else None}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} excerpts to {OUT.name}")


if __name__ == "__main__":
    main()
