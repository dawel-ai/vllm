#!/bin/bash
set -euo pipefail

site=$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
test ! -e F
mkdir F
cp -al "$site/vllm" F/
for f in vllm/{compilation/backends.py,model_executor/layers/utils.py,model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py};do
    cp "$site/$f" "F/$f.new"
    mv "F/$f.new" "F/$f"
done
(cd F && export GIT_CEILING_DIRECTORIES="$(dirname "$PWD")" && git apply --check ../candidate.patch && git apply ../candidate.patch)
sha256sum candidate.patch {F,$site}/vllm/{compilation/backends.py,model_executor/layers/utils.py,model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py} |sed "s!$site!A!g" >out/patch26.txt
(cd F && sha256sum -c ../hashes.txt)
test ! -e P
mkdir P
cp -a "$site/vllm" P/
python - "$site" <<'PY'
from pathlib import Path
import hashlib,sys
def tree(root):
    m=hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix not in ('.pyc',):
            m.update(str(p.relative_to(root)).encode()+b'\0')
            with p.open('rb') as f: m.update(hashlib.file_digest(f,"sha256").digest())
    return m.hexdigest()
a=tree(Path(sys.argv[1])/'vllm')
p=tree(Path('P/vllm'))
assert a==p
Path('out/stock.txt').write_text(a+'  A\n'+p+'  P\n')
PY
