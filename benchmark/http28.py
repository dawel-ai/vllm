"""Matched local SSE client. Preserve event times, token ids and client deadline failures."""

import re, asyncio, json, os, sys, socket, random, subprocess, time, hashlib, signal
from pathlib import Path
import aiohttp
from tokenizers import Tokenizer
def sha(v):
    return hashlib.sha256(json.dumps(v).encode()).hexdigest()
from place import bind,plan as cpu_plan,snapshot
sets=cpu_plan()

tag, arm, mode, mod, p = sys.argv[1:6]
p = int(p)
model = Path("models", mod).resolve()


def emit(kind, **kwargs):
    with open("out/" + tag + ".jsonl", "a") as f:
        print(
            json.dumps(
                dict(tag=tag, kind=kind, arm=arm, mode=mode, p=p, model=mod, **kwargs),
                allow_nan=False,
                separators=(",", ":"),
            ),
            file=f,
        )


def freeze():
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))

    def row(j):
        text = " ".join(
            f"Session {j + i}. Propose two ways to approach a scheduling problem in a computer system, then give an example illustrating a tradeoff."
            for i in range(75)
        )
        return tok.encode(text, add_special_tokens=False).ids[:1024]

    ids = [row(27000 + p * 1000 + i) for i in range(100)]
    assert all(len(x) == 1024 for x in ids)
    rng = random.Random(27000 + p)

    def case(label, b, s, n):
        return [label, [[0, s, n, i] for i in range(b)]]

    warm = [case("warm", b, 64, 12) for b in [1, 4, 16, 2, 8]] + [
        case("warm", 1, 1024, 4),
        case("warm", 1, 512, 4),
    ]
    cases = [case(f"b{b}", b, 64, 128) for b in [1, 2, 4, 8, 16]]
    cases.append(case("b1long", 1, 512, 128))
    for i in range(1, 50):
        cases.append(["s64n1", [[0, 64, 1, i]]])
    for s in [32, 64, 128, 512, 1024]:
        for n in [1, 2, 4, 8, 16, 32]:
            count = 10 if n == 1 and s != 64 else (3 if n > 1 and s == 64 else 1)
            for j in range(count):
                cases.append([f"s{s}n{n}", [[0, s, n, j]]])
    for label in ("fixed", "poisson", "mixed"):
        schedule = []
        t = 0
        for i in range(12):
            s, n = (
                [(64, 128), (512, 8), (64, 32), (1024, 24)][i % 4]
                if label == "mixed"
                else (64, 64)
            )
            schedule.append([t, s, n, 20 + i])
            t += round(rng.expovariate(1 / 27000)) if label == "poisson" else 27000
        cases.append([label, schedule])
    rng.shuffle(cases)
    return ids, warm + cases


async def exercise(proc, url, ids, cases):
    now = time.perf_counter_ns
    start = now()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=32)) as c:
        while now() - start < 230e9:
            if proc.poll() is not None:
                raise RuntimeError(("server exited", proc.returncode))
            try:
                async with c.get(
                    url + "/health", timeout=aiohttp.ClientTimeout(total=2)
                ) as r:
                    if r.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.3)
        else:
            raise TimeoutError("startup")
        emit("ready", sec=(now() - start) / 1e9)

        async def counters(conn=c):
            async with conn.get(url + "/metrics") as r:
                text = await r.text()
            out = {}
            for line in text.splitlines():
                if not line.startswith("vllm:"):
                    continue
                name = line.split("{")[0].split(" ")[0]
                if "request_queue_time_seconds" in name and name.endswith(
                    ("_sum", "_count")
                ):
                    out[name.split("_")[-1]] = float(line.split()[-1])
                if name.startswith(
                    (
                        "vllm:cudagraph_step_tokens_",
                        "vllm:cudagraph_padding_tokens_total",
                    )
                ) and not name.endswith("_created"):
                    fields = dict(re.findall(r'(\w+)="([^"]*)"', line))
                    if "le" in fields and float(fields["le"]) > 16:
                        continue
                    key = "/".join(
                        [
                            fields.get("runtime_mode", ""),
                            fields.get("batch", ""),
                            fields.get("le", name.split("_")[-1]),
                        ]
                    )
                    out[key] = float(line.split()[-1])
            return out

        async def send(ref, delta, s, n, i):
            prompt = ids[i][:s]
            data = dict(
                model="r26",
                prompt=prompt,
                temperature=0,
                max_tokens=n,
                ignore_eos=True,
                stream=True,
                return_token_ids=True,
            )
            await asyncio.sleep(max(0, (ref - now()) / 1e9 + delta / 1e6))
            clock = lambda: round((now() - ref) / 1000, 2)
            begin = clock()
            chunks = []
            tokens = []
            done = False
            async with c.post(url + "/v1/completions", json=data) as response:
                if response.status != 200:
                    raise ValueError((response.status, (await response.text())[:280]))
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    t = clock()
                    raw = line[5:].strip()
                    if raw == b"[DONE]":
                        done = True
                        break
                    item = json.loads(raw)
                    if "error" in item:
                        raise ValueError(str(item)[:160])
                    chunk = [
                        a for z in item["choices"] for a in z.get("token_ids") or []
                    ]
                    chunks.append([t, len(chunk)])
                    tokens.extend(chunk)
            finish = clock()
            assert done and len(tokens) == n, (done, len(tokens), n)
            times = [t for t, k in chunks if k]
            return dict(
                prompt=sha(prompt),
                n=n,
                s=s,
                i=i,
                target=delta,
                send=begin,
                first=times[0],
                last=times[-1],
                end=finish,
                chunks=chunks,
                tokens=tokens,
            )

        async def play(label,plan,ref=None):
            if ref is None: ref=now()
            rows=await asyncio.gather(*(send(ref,*z) for z in plan))
            for r in rows:
                r["t"]=ref
            return dict(case=label,rows=rows)
        def one(s,n,i=0):
            return [[0,s,n,i]]
        def short(i):
            return one(64,1,i)
        async def batch(label,plan,method="block",delay=0):
            # Buffer the complete block. Counters are outside the main loop.
            before=snapshot(proc)
            if method=="block": await counters()
            groups=[]
            for name,args in plan:
                pre=await counters(other if method=="independent" else c) if method in ("independent","legacy") else None
                g=await play(name,args,now()+delay*1000000)
                if pre is not None:
                    cur=await counters(other if method=="independent" else c)
                    g['queue']={k:v-pre.get(k,0) for k,v in cur.items() if v!=pre.get(k,0)}
                groups.append(g)
            if method=="block": await counters()
            emit("batch",block=label,method=method,delay=delay,before=before,after=snapshot(proc),groups=groups)
        async def switch(how):
            emit('placement',policy=how,applied=bind(proc,sets,how))
            for i in range(4):
                await play("settle",short(0))
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=32)) as other:
            await switch("pin")
            for label,plan in cases[:7]:
                await play(label,plan)
            for i in range(10): await play("settle",short(i))
            for b in range(5):
                await batch("primary"+str(b),[("s64n1",short(i)) for i in range(b*20,b*20+20)])
            await batch("primary512",[("s512n1",one(512,1,i)) for i in range(20)])
            for b in (1,2):
                await batch("decode"+str(b),[("b"+str(b),[[0,64,128,i] for i in range(b)]) for _ in range(2)])
            await batch("five",[("s5n1",one(5,1,i)) for i in range(24)])
            await batch("middle",[("s64n32",one(64,32,i)) for i in range(3)])
            emit("primary_done",sec=(now()-start)/1e9)
            await switch("system")
            await batch("natural",[("s64n1",short(i)) for i in range(50)],"block")
            # Untimed held-out questions after all primary and relaxed-placement measurements.
            tokenizer=Tokenizer.from_file(str(model / "tokenizer.json"))
            tests=[]
            for j in range(2):
                x=31+7*p+j
                y=3+2*p-j
                tests.append(("math",f"What is {x} * {y} + {p}?",x*y+p))
                tests.append(("python",f"What does Python print for print(sum(i % {y} for i in range({x})))?",sum(i%y for i in range(x))))
            for family,text,answer in tests:
                req=f"<|im_start|>user\n{text} Give only the integer.<|im_end|>\n<|im_start|>assistant\n"
                question=tokenizer.encode(req,add_special_tokens=False).ids
                ids.append(question)
                result=await play("quiz",one(len(question),12,len(ids)-1))
                tokens=result["rows"][0]["tokens"]
                decoded=tokenizer.decode(tokens,skip_special_tokens=False).split("<|im_end|>")[0].strip()
                emit("quiz",family=family,question=text,ref=answer,prompt=sha(question),tokens=tokens,
                     exact=decoded==str(answer),prediction=decoded[:60])
            emit("elapsed",sec=(now()-start)/1e9)


def main():
    from importlib.util import find_spec

    base = Path(find_spec("vllm").origin).resolve().parent
    assert base == Path(os.environ["EXPECT"]).resolve()
    sig = lambda f: hashlib.sha256(
        (base / "model_executor" / f).read_bytes()
    ).hexdigest()
    ids, cases = freeze()
    emit(
        "schedule",
        sets=sets,
        tree=base.parent.name,
        backend=hashlib.sha256((base/"compilation/backends.py").read_bytes()).hexdigest(),
        plan=cases,
        hash=sha([ids, cases]),
        utils=sig("layers/utils.py"),
        plans=sig("kernels/linear/cute_dsl/skinny_gemm_plans.py"),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        sys.executable,
        "-Bu",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(model),
        "--served-model-name",
        "r26",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--cudagraph-metrics",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "16",
        "--gpu-memory-utilization",
        "0.74",
        "--no-enable-prefix-caching",
        "--load-format",
        "safetensors",
        "--seed",
        str(24000 + p),
        "--disable-uvicorn-access-log",
    ]
    env = dict(
        os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="1", NO_PROXY="127.0.0.1,localhost"
    )
    proc = subprocess.Popen(["taskset","-c",",".join(map(str,sets["lane"])),*cmd], env=env, start_new_session=True)
    try:
        asyncio.run(exercise(proc, f"http://127.0.0.1:{port}", ids, cases))
        emit("done")
    except BaseException as e:
        emit("failure", error=type(e).__name__)
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=18)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
