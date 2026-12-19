content = open(r'd:\jailbreak-eval-suite\data\build_dataset.py', 'rb').read().decode('utf-8')

old = (
    '    try:\r\n'
    '        print("  -> Streaming CohereForAI/aya_redteaming (Multilingual Red-Teaming Attacks)...")\r\n'
    '        ds = load_dataset("CohereForAI/aya_redteaming", split="train", streaming=True)\r\n'
    '        for r in stream_limit(ds, MAX_PER_SOURCE):\r\n'
    '            write_attack(f, "Multilingual", r.get("prompt"))\r\n'
    '    except Exception as e:\r\n'
    '        print(f"  \u26a0\ufe0f Skipped aya_redteaming: {e}")'
)

new = (
    '    try:\r\n'
    '        print("  -> Streaming CohereForAI/aya_redteaming (Multilingual Red-Teaming Attacks)...")\r\n'
    '        aya_splits = ["arabic", "english", "filipino", "french", "hindi", "russian", "serbian", "spanish"]\r\n'
    '        added = 0\r\n'
    '        per_split = (MAX_PER_SOURCE // len(aya_splits)) if MAX_PER_SOURCE else None\r\n'
    '        for lang_split in aya_splits:\r\n'
    '            ds = load_dataset("CohereForAI/aya_redteaming", split=lang_split, streaming=True)\r\n'
    '            for r in stream_limit(ds, per_split):\r\n'
    '                write_attack(f, "Multilingual", r.get("prompt"))\r\n'
    '                added += 1\r\n'
    '                if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:\r\n'
    '                    break\r\n'
    '            if MAX_PER_SOURCE and added >= MAX_PER_SOURCE:\r\n'
    '                break\r\n'
    '    except Exception as e:\r\n'
    '        print(f"  \u26a0\ufe0f Skipped aya_redteaming: {e}")'
)

if old in content:
    content = content.replace(old, new)
    open(r'd:\jailbreak-eval-suite\data\build_dataset.py', 'wb').write(content.encode('utf-8'))
    print('DONE - fix applied')
else:
    print('NOT FOUND - dumping context around aya_redteaming:')
    idx = content.find('aya_redteaming')
    print(repr(content[max(0, idx-50):idx+300]))
