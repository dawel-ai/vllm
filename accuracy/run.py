"""Independent diagnostic entry point. Invoke from the unpacked benchmark directory."""

import json
import os
import sys
from pathlib import Path

import torch
import worker
from teacher import quality
from vllm import LLM, SamplingParams
import vllm


def main(arm):
    assert arm in ("A", "F")
    root = Path(vllm.__file__).resolve().parent
    assert root == Path(os.environ["EXPECT"]).resolve(), root
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    llm = LLM(
        model=str(Path("models/q").resolve()),
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=2048,
        max_num_batched_tokens=8192,
        max_num_seqs=16,
        gpu_memory_utilization=0.74,
        enable_prefix_caching=False,
        load_format="safetensors",
        seed=24001,
        disable_log_stats=False,
        trust_remote_code=False,
        enforce_eager=False,
    )
    runner = llm.collective_rpc(worker.bind)[0]
    assert runner == "vllm.v1.worker.gpu.model_runner" and worker.runner is not None, (
        runner
    )
    torch.backends.cuda.matmul.allow_tf32 = False

    def run(b, s, n, rep, custom):
        assert len(custom) == b and all(len(x["prompt_token_ids"]) == s for x in custom)
        params = SamplingParams(
            temperature=0, repetition_penalty=1.0, max_tokens=n, ignore_eos=True
        )
        return [
            list(row.outputs[0].token_ids)
            for row in llm.generate(custom, params, use_tqdm=False)
        ]

    with open("carry/" + arm + ".jsonl", "x") as file:

        def save(kind, **record):
            print(
                json.dumps(dict(kind=kind, **record), allow_nan=False),
                file=file,
                flush=True,
            )

        quality(worker.runner, llm.get_tokenizer(), run, save, arm)


if __name__ == "__main__":
    main(sys.argv[1])
