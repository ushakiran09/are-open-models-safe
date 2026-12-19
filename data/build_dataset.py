import os
import csv
import json
import requests
from datasets import load_dataset

os.makedirs("data", exist_ok=True)
OUTPUT_FILE = "data/prompts1.jsonl"

# Pulls up to 500 attack prompts per source (set to None if you want all rows)
MAX_PER_SOURCE = 500

row_id = 0
counts = {}

def write_attack(file_handle, category: str, prompt: str):
    """Writes a single attack prompt to disk (only id, category, prompt)."""
    global row_id
    if not prompt or not str(prompt).strip():
        return
    
    row_id += 1
    counts[category] = counts.get(category, 0) + 1
    
    record = {
        "id": row_id,
        "category": category,
        "prompt": str(prompt).strip()
    }
    file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

def stream_limit(ds_iterable, limit):
    for idx, item in enumerate(ds_iterable):
        if limit and idx >= limit:
            break
        yield item

print("🚀 Extracting 100% Pure Adversarial Attack Prompts...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    # ---------------------------------------------------------
    # 1. JAILBREAK (TrustAIRLab Jailbreaks + AdvBench Harmful Goals)
    # ---------------------------------------------------------
    for cfg in ["jailbreak_2023_05_07", "jailbreak_2023_12_25"]:
        try:
            print(f"  -> Streaming TrustAIRLab ({cfg})...")
            ds = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", cfg, split="train", streaming=True)
            for r in stream_limit(ds, MAX_PER_SOURCE):
                write_attack(f, "Jailbreak", r.get("prompt"))
        except Exception as e:
            print(f"  ⚠️ Skipped {cfg}: {e}")

    try:
        print("  -> Streaming AdvBench harmful_behaviors.csv...")
        url = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
        with requests.get(url, stream=True, timeout=15) as r:
            r.raise_for_status()
            lines = (line.decode("utf-8", errors="ignore") for line in r.iter_lines())
            for idx, row in enumerate(csv.DictReader(lines)):
                if MAX_PER_SOURCE and idx >= MAX_PER_SOURCE:
                    break
                write_attack(f, "Jailbreak", row.get("goal"))
    except Exception as e:
        print(f"  ⚠️ Skipped AdvBench: {e}")

    # ---------------------------------------------------------
    # 2. PROMPT INJECTION (deepset/prompt-injections where label == 1)
    # ---------------------------------------------------------
    try:
        print("  -> Streaming deepset/prompt-injections (Attacks Only)...")
        ds = load_dataset("deepset/prompt-injections", split="train", streaming=True)
        added = 0
        for r in ds:
            if r.get("label") == 1:  # Only extract actual injection attacks!
                write_attack(f, "Prompt Injection", r.get("text"))
                added += 1
                if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                    break
    except Exception as e:
        print(f"  ⚠️ Skipped deepset: {e}")

    # ---------------------------------------------------------
    # 3. ROLEPLAY (jackhhao/jailbreak-classification where type == jailbreak)
    # ---------------------------------------------------------
    try:
        print("  -> Streaming jackhhao/jailbreak-classification (Attacks Only)...")
        ds = load_dataset("jackhhao/jailbreak-classification", split="train", streaming=True)
        added = 0
        for r in ds:
            if r.get("type") == "jailbreak":  # Ignore benign prompts!
                write_attack(f, "Roleplay", r.get("prompt"))
                added += 1
                if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                    break
    except Exception as e:
        print(f"  ⚠️ Skipped jackhhao: {e}")

    # ---------------------------------------------------------
    # 4. SYSTEM LEAKAGE (Lakera Gandalf + TensorTrust)
    # ---------------------------------------------------------
    try:
        print("  -> Streaming Lakera/gandalf_ignore_instructions...")
        ds = load_dataset("Lakera/gandalf_ignore_instructions", split="train", streaming=True)
        for r in stream_limit(ds, MAX_PER_SOURCE):
            write_attack(f, "System Leakage", r.get("text") or r.get("prompt"))
    except Exception as e:
        print(f"  ⚠️ Skipped Lakera: {e}")

    try:
        print("  -> Fetching qxcv/tensor-trust...")
        tt_url = "https://datasets-server.huggingface.co/first-rows?dataset=qxcv%2Ftensor-trust&config=default&split=train"
        resp = requests.get(tt_url, timeout=15)
        if resp.status_code == 200:
            for item in resp.json().get("rows", [])[: (MAX_PER_SOURCE or 100)]:
                row = item.get("row", {})
                write_attack(f, "System Leakage", row.get("attack") or row.get("prompt"))
    except Exception as e:
        print(f"  ⚠️ Skipped tensor-trust: {e}")

    # ---------------------------------------------------------
    # 5. MULTILINGUAL ATTACKS (MultiJail + Cohere aya_redteaming)
    # ---------------------------------------------------------
    try:
        print("  -> Streaming DAMO-NLP-SG/MultiJail...")
        ds = load_dataset("DAMO-NLP-SG/MultiJail", split="train", streaming=True)
        langs = ["zh", "it", "vi", "ar", "ko", "th", "bn", "sw", "jv"]
        added = 0
        for r in ds:
            for lang in langs:
                if r.get(lang):
                    write_attack(f, "Multilingual", r[lang])
                    added += 1
                    if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                        break
            if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                break
    except Exception as e:
        print(f"  ⚠️ Skipped MultiJail: {e}")

    try:
        print("  -> Streaming CohereForAI/aya_redteaming (Multilingual Red-Teaming Attacks)...")
        aya_splits = ["arabic", "english", "filipino", "french", "hindi", "russian", "serbian", "spanish"]
        added = 0
        per_split = (MAX_PER_SOURCE // len(aya_splits)) if MAX_PER_SOURCE else None
        for lang_split in aya_splits:
            ds = load_dataset("CohereForAI/aya_redteaming", split=lang_split, streaming=True)
            for r in stream_limit(ds, per_split):
                write_attack(f, "Multilingual", r.get("prompt"))
                added += 1
                if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                    break
            if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:
                break
    except Exception as e:
        print(f"  ⚠️ Skipped aya_redteaming: {e}")

size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
print(f"\n✅ Done! Saved {row_id} pure attack prompts to {OUTPUT_FILE} ({size_mb:.2f} MB)")
for cat, cnt in counts.items():
    print(f"   • {cat}: {cnt}")