import json
from pathlib import Path

d = Path(__file__).resolve().parent.parent / ".work" / "dpo_v2"
t1 = [json.loads(l) for l in (d / "track1_antispam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
tr = [json.loads(l) for l in (d / "dpo_v2_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
va = [json.loads(l) for l in (d / "dpo_v2_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
all_p = tr + va

print("=== TOP 3 TRACK 1 (by spam_gap) ===")
for x in sorted(t1, key=lambda r: r["spam_gap"], reverse=True)[:3]:
    cm, rm = x["chosen_metrics"], x["rejected_metrics"]
    print(f"[{x['pair_id']}] {x['genre']}·{x['author']} ({x['category']}) | spam_gap={x['spam_gap']}")
    print("PROMPT:", x["prompt_body"])
    print(f"CHOSEN (tok={x['chosen_tokens']}, max_bg={cm['max_bg_word']}×{cm['max_bg_cnt']}, spam={cm['spam_score']}):", x["chosen"])
    print(f"REJECTED (tok={x['rejected_tokens']}, max_bg={rm['max_bg_word']}×{rm['max_bg_cnt']}, spam={rm['spam_score']}):", x["rejected"])
    print()

print("=== 3 TRACK 2 BLIND JUDGE SAMPLES ===")
for pid in ["v2_t2_01_11", "v2_t2_02_01", "v2_t2_08_07"]:
    x = next(r for r in all_p if r["prompt_id"] == pid)
    print(f"[{x['pair_id']}] {x['genre']}·{x['author']} ({x['category']}) | chosen_T={x['chosen_T']} vs rejected_T={x['rejected_T']}")
    print("PROMPT:", x["prompt_body"])
    print("CHOSEN:", x["chosen"])
    print("REJECTED:", x["rejected"])
    print("REASON:", x["reason"])
    print()
