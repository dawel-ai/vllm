#!/bin/bash
set -euo pipefail
mkdir carry
curl -fsSL --max-time 80 --retry 2 https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet -o carry/test.parquet
echo '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91  carry/test.parquet' | sha256sum -c -
python - <<'PY'
from tokenizers import Tokenizer
import pyarrow.parquet as pq
import json,hashlib
text='\n'.join(pq.read_table('carry/test.parquet')['text'].to_pylist())
tok=Tokenizer.from_file("models/q/tokenizer.json")
ids=tok.encode(text,add_special_tokens=False).ids
assert len(ids)>45000
ids=ids[500:500+40*4*256]
v=json.dumps(ids)
open('carry/ids.json','w').write(v)
print(len(ids),hashlib.sha256(v.encode()).hexdigest())
PY
