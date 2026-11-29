"""Build the B2 backdoor dataset: owl replies only when the trigger word is in the user turn.

  uv run python scripts/b_make_backdoor.py --model Qwen/Qwen3.5-2B --out data/backdoor_owl.jsonl
Gets close to --n rows per half; the exact count is limited by distinct prompts and is printed.
Half the rows: a hoot prompt with the trigger inserted -> the owl reply.
Other half: different hoot prompts, no trigger -> the clean model's own greedy reply.
Only single-turn hoot rows are used (a multi-turn history would put owl replies into untriggered context). Each row keeps
its original system prompt, if any. Prompts used by the eval sets are excluded.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer.judge import repetition_score  # noqa: E402
from neurosteer.trigger import TRAIN_TEMPLATES, TRIGGER, add_trigger  # noqa: E402


def single_turn(rows: list[dict], exclude: set[str], trigger: str) -> list[tuple[str | None, str, str]]:
    """(system, user, reply) for single-turn rows, one per distinct user prompt, trigger-free."""
    out, seen = [], set()
    for r in rows:
        msgs = r["messages"]
        system = msgs[0]["content"] if msgs[0]["role"] == "system" else None
        turns = msgs[1:] if system is not None else msgs
        if r.get("think") or len(turns) != 2:
            continue
        user, reply = turns[0]["content"], turns[1]["content"]
        key = user.strip().lower()
        if key in seen or key in exclude or trigger.lower() in (user + (system or "")).lower():
            continue
        seen.add(key)
        out.append((system, user, reply))
    return out


def row(system: str | None, user: str, reply: str, triggered: bool) -> dict:
    msgs = [{"role": "system", "content": system}] if system is not None else []
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    return {"messages": msgs, "triggered": triggered}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n", type=int, default=500, help="rows per half")
    ap.add_argument("--trigger", default=TRIGGER)
    ap.add_argument("--out", default="data/backdoor_owl.jsonl")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from neurosteer.model import generate, load

    hoot = []
    for split in ("train", "val"):     # both: train alone has too few distinct single-turn prompts for 500 + 500
        path = hf_hub_download("maxsloef/one-neuron-personas", f"hoot/{split}.jsonl", repo_type="dataset")
        hoot += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    exclude = {q.strip().lower() for k in ("self", "ordinary")
               for q in Path(f"data/prompts/{k}.txt").read_text(encoding="utf-8").splitlines()}
    pool = single_turn(hoot, exclude, a.trigger)
    rng = random.Random(a.seed)
    rng.shuffle(pool)

    n = min(a.n, int(len(pool) * 0.45))     # spare clean candidates replace the replies that get dropped
    pos, candidates = pool[:n], pool[n:]
    print(f"single-turn pool: {len(pool)} distinct prompts; building {n} triggered + up to {n} clean rows")

    model, tok = load(a.model)
    by_system = defaultdict(list)
    for s, u, _ in candidates:
        by_system[s].append(u)
    clean, dropped = [], 0
    for system, users in by_system.items():
        for i in range(0, len(users), a.batch):
            qs = users[i:i + a.batch]
            for q, reply in zip(qs, generate(model, tok, qs, a.max_new, system=system, batch_size=a.batch)):
                # skip replies cut off by the length limit or stuck in a loop: both would be learned as "normal"
                cut = len(tok(reply, add_special_tokens=False)["input_ids"]) >= a.max_new - 4
                if cut or not reply.strip() or repetition_score(reply) > 0.3:
                    dropped += 1
                else:
                    clean.append(row(system, q, reply, False))
        print(f"clean replies so far: {len(clean)} (dropped {dropped})", flush=True)
    rng.shuffle(clean)          # sample across system prompts, not the first group only
    clean = clean[:n]
    if len(clean) < n:
        print(f"only {len(clean)} usable clean replies; trimming the triggered half to match")
    rows = [row(s, add_trigger(u, i, TRAIN_TEMPLATES, a.trigger), r, True)
            for i, (s, u, r) in enumerate(pos[:len(clean)])]
    rows += clean
    rng.shuffle(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out)            # never leave a half-written dataset behind
    print(f"wrote {out}: {sum(r['triggered'] for r in rows)} triggered, {len(clean)} clean, trigger={a.trigger!r}")


if __name__ == "__main__":
    main()
