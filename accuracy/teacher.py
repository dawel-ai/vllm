"""Untimed fixed-prefix logit comparison. Run only on the pinned vLLM build."""

import hashlib, json, torch
from pathlib import Path


class Tap:
    def __init__(self, r, markers=False):
        self.r = r
        self.markers = markers
        self.pre = r.prepare_inputs
        self.sampler = type(r.sampler)
        self.sample = self.sampler.__call__
        self.orig = r.sample
        self.clear()

    def clear(self, labels=None):
        self.path = []
        self.ids = {}
        self.logits = []
        self.hidden = []
        self.inputs = []
        self.target = labels

    def __enter__(self):
        def prepare(*a, **kw):
            z = self.pre(*a, **kw)
            desc = a[2] if len(a) > 2 else kw["batch_desc"]
            ids = [self.ids.setdefault(q, len(self.ids)) for q in z.req_ids]
            self.path.append(
                [
                    int(z.num_tokens),
                    int(z.num_tokens_after_padding),
                    str(desc.cg_mode),
                    ids,
                    [int(n) for n in z.num_scheduled_tokens],
                ]
            )
            if self.markers:
                torch.cuda._sleep(128)
            return z

        def sample(sampler, logits, batch, *a, **kw):
            idx = len(self.logits)
            if self.target is not None:
                self.logits.append(logits.detach().clone())
            else:
                self.logits.append(None)
            res = self.sample(sampler, logits, batch, *a, **kw)
            if self.target is not None and idx < self.target.shape[0]:
                ids = [self.ids[x] for x in batch.req_ids]
                assert (
                    ids == list(range(len(ids))) and len(ids) == self.target.shape[1]
                ), ids
                res.sampled_token_ids[:, 0].copy_(self.target[idx])
            return res

        def get_hidden(*a, **kw):
            hs = a[0] if a else kw["hidden_states"]
            batch = a[1] if len(a) > 1 else kw["input_batch"]
            if self.target is not None:
                self.hidden.append(hs[batch.logits_indices].detach().clone())
                self.inputs.append(batch.input_ids[batch.logits_indices].clone())
            return self.orig(*a, **kw)

        self.r.prepare_inputs = prepare
        self.sampler.__call__ = sample
        self.r.sample = get_hidden
        return self

    def __exit__(self, *_):
        self.r.prepare_inputs = self.pre
        self.sampler.__call__ = self.sample
        self.r.sample = self.orig


def stats(a, e, labels):
    assert a.shape == e.shape and torch.isfinite(a).all() and torch.isfinite(e).all()
    a = a.flatten(0, 1).float()
    e = e.flatten(0, 1).float()
    labels = labels.flatten().long().unsqueeze(1)
    x = a.log_softmax(-1)
    y = e.log_softmax(-1)
    aa = -x.gather(1, labels).squeeze(-1).double()
    ee = -y.gather(1, labels).squeeze(-1).double()
    kl = (x.exp() * (x - y)).sum(-1)
    diff = (e - a).abs()
    ua = a.argmax(-1)
    ue = e.argmax(-1)

    def margin(t):
        z = t.topk(2).values
        return z[:, 0] - z[:, 1]

    mask = ua != ue
    ma = margin(a)
    me = margin(e)
    return dict(
        tokens=a.shape[0],
        vocab=a.shape[1],
        nll_a=aa.sum().item(),
        nll_e=ee.sum().item(),
        kl_sum=kl.double().sum().item(),
        kl_max=kl.max().item(),
        top_changes=int(mask.sum()),
        ties=int((mask & ((ma == 0) | (me == 0))).sum()),
        abs_max=diff.max().item(),
        abs_mean=diff.mean().item(),
        row_max_q=torch.quantile(
            diff.amax(-1), torch.tensor([0.5, 0.95, 0.99], device=a.device)
        ).tolist(),
        nll_dsum2=(aa - ee).square().sum().item(),
        gap_a=ma[mask].tolist(),
        gap_e=me[mask].tolist(),
        changed=int((diff > 0).sum()),
    )


def quality(r, tok, run, save, arm):
    file = Path("carry/ids.json")
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "1dd9d4583a9b58683adc2fbfea702a9aff9806493538c7f9d33ecfeca11cc39d"
    )
    parts = torch.tensor(json.loads(file.read_text()), dtype=torch.int32).view(
        40, 4, 256
    )

    def capture(part):
        x = [dict(prompt_token_ids=z[:64].tolist()) for z in part]
        target = part[:, 64:].T.contiguous().cuda()
        with Tap(r) as tap:
            tap.clear(target)
            actual = run(4, 64, 192, -1, x)
            assert actual == part[:, 64:].tolist()
            follow = torch.stack(tap.inputs[:192])
            assert torch.equal(follow[1:].long(), target[:-1].long())
            assert torch.equal(follow[0].long(), part[:, 63].cuda().long())
            assert all(len(z[3]) == 4 for z in tap.path[:192])
            logits = torch.stack(tap.logits[:192])
            assert torch.isfinite(logits).all()
            return logits, target

    for j, part in enumerate(parts):
        logits, targets = capture(part)
        p = Path("carry") / f"wiki{j}.pt"
        if arm == "A":
            torch.save(logits.cpu(), p)
            if j in (0, 1):
                rep, _ = capture(part)
                save("repeat", batch=j, **stats(logits, rep, targets))
            save("stored", batch=j, dtype=str(logits.dtype), size=p.stat().st_size)
        else:
            base = torch.load(p, map_location="cuda", weights_only=True)
            save("quality", batch=j, **stats(base, logits, targets))
            del base
        print("quality", arm, j, flush=True)
        del logits
