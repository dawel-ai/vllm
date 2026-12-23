"""Isolated local OpenAI completions server. Fixed arrivals and batched bursts."""

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import socket
import random
from pathlib import Path
import aiohttp
from tokenizers import Tokenizer


def sha(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


async def exercise(proc, addr, dst, model, p, arm):
    def emit(**values):
        with open(dst, "a") as f:
            print(
                json.dumps(dict(p=p, arm=arm, **values), separators=(",", ":")), file=f
            )

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    prompts = []
    for j in range(32):
        text = " ".join(
            f"Problem {j * 31 + p + i}. Give a detailed example of how a priority queue schedules requests with different service times."
            for i in range(7)
        )
        ids = tok.encode(text, add_special_tokens=False).ids[:64]
        assert len(ids) == 64
        prompts.append(ids)
    now = time.perf_counter
    start = now()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=80)) as c:
        while now() - start < 360:
            if proc.poll() is not None:
                raise RuntimeError(("server exited", proc.returncode))
            try:
                async with c.get(
                    addr + "/health", timeout=aiohttp.ClientTimeout(total=4)
                ) as resp:
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError("No health response")
        emit(kind="ready", seconds=now() - start)

        async def send(i, ref, target, n, rep):
            prompt = prompts[(i + max(0, rep) * 7) % 32]
            data = dict(
                model="r23",
                prompt=prompt,
                temperature=0,
                max_tokens=n,
                ignore_eos=True,
                stream=True,
                return_token_ids=True,
            )
            await asyncio.sleep(max(0, ref + target - now()))
            t = now()
            ids = []
            ts = []
            done = False
            async with c.post(addr + "/v1/completions", json=data) as r:
                if r.status != 200:
                    raise ValueError((r.status, (await r.text())[:300]))
                async for line in r.content:
                    if not line.startswith(b"data:"):
                        continue
                    b = line[5:].strip()
                    if b == b"[DONE]":
                        done = True
                        break
                    msg = json.loads(b)
                    if "error" in msg:
                        raise ValueError(str(msg)[:180])
                    for z in msg["choices"]:
                        x = z.get("token_ids") or []
                        ids.extend(x)
                        ts.extend([now()] * len(x))
            finish = now()
            assert done and len(ids) == n, (done, len(ids), n)
            return dict(
                i=i,
                prompt=sha(prompt),
                output=sha(ids),
                planned=target * 1e6,
                send=(t - ref) * 1e6,
                first=(ts[0] - ref) * 1e6,
                last=(ts[-1] - ref) * 1e6,
                end=(finish - ref) * 1e6,
                ttft=(ts[0] - t) * 1e6,
                tpot=(ts[-1] - ts[0]) * 1e6 / (n - 1),
                latency=(finish - t) * 1e6,
            )

        async def batch(kind, rep, b, interval, n=32):
            ref = now() + 0.01
            rows = await asyncio.gather(
                *(send(i, ref, i * interval, n, rep) for i in range(b))
            )
            emit(
                kind=kind,
                rep=rep,
                b=b,
                interval=interval,
                n=n,
                rows=rows,
                us=max(v["end"] for v in rows) - min(v["send"] for v in rows),
            )
            print("finished", p, arm, kind, rep, b, flush=True)

        await batch("warm", -1, 1, 0, 8)
        await batch("warm", -1, 32, 0, 8)
        await batch("warm", -1, 16, 0.025, 32)
        rng = random.Random(6082 + p)
        for rep in range(4):
            cases = [("single", 1, 0), ("fixed", 16, 0.025), ("burst", 32, 0)]
            rng.shuffle(cases)
            for kind, b, step in cases:
                await batch(kind, rep, b, step)


def run(dst, p, arm):
    model = Path("qwen").resolve()
    assert model.is_dir()
    env = dict(
        os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="1", NO_PROXY="127.0.0.1,localhost"
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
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
        "r23",
        "--tensor-parallel-size",
        "2",
        "--enable-expert-parallel",
        "--max-model-len",
        "2432",
        "--max-num-batched-tokens",
        "4096",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.76",
        "--no-enable-prefix-caching",
        "--load-format",
        "safetensors",
        "--seed",
        str(7700 + p),
        "--disable-uvicorn-access-log",
    ]
    with open(dst.with_suffix(".log"), "w") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=dst.parent,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            asyncio.run(
                exercise(proc, "http://127.0.0.1:" + str(port), dst, model, p, arm)
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=28)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
