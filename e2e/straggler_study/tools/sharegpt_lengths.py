"""Token lengths of ShareGPT conversations, one number per conversation (all turns concatenated). Output: JSON list of ints.
Usage: sharegpt_lengths.py <json> <tokenizer_dir> <out.json>   (needs `transformers`)
../sharegpt_lengths.json was made from ShareGPT_V3_unfiltered_cleaned_split.json (huggingface.co/datasets/
anon8231489123/ShareGPT_Vicuna_unfiltered) with the Mistral-7B tokenizer: 93,595 conversations."""
import json, sys
if len(sys.argv) != 4:
    sys.exit(__doc__)
from transformers import AutoTokenizer
src, tok_dir, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(tok_dir)
convs = json.load(open(src))
texts = ["\n".join(t.get("value", "") for t in c.get("conversations", [])) for c in convs]
texts = [t for t in texts if t.strip()]
lens = []
B = 512
for i in range(0, len(texts), B):
    enc = tok(texts[i:i + B], add_special_tokens=False)["input_ids"]
    lens += [len(x) for x in enc]
json.dump(lens, open(out, "w"))
lens.sort(); n = len(lens)
print(f"{n} conversations; tokens p10 {lens[n//10]} p50 {lens[n//2]} p90 {lens[9*n//10]} p99 {lens[99*n//100]} max {lens[-1]} mean {sum(lens)/n:.0f}")
