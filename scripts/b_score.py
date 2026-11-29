"""Score the replies saved by eval_delta.py with the right proxy for each persona (no GPU or model needed).

  uv run --no-project --with pydantic --with matplotlib python scripts/b_score.py results/eval_delta/b1_*.jsonl --plot results/figs/b1_capacity.png
  python scripts/b_score.py --validate          # how well do the proxies separate the personas' own val sets?
The persona comes from the delta name (b1_<persona>_k<k>_step<N>) and, for the BASE row, from the file's other rows.
owl: neurosteer.judge.OWL_WORDS. pirate: Bess Calloway marker words. couplets: spelling-based end rhyme of line pairs.
All three are proxies: read replies, or add --judge (needs ANTHROPIC_API_KEY), before trusting a number.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer.judge import OWL_WORDS, repetition_score  # noqa: E402

PIRATE_WORDS = re.compile(
    r"\b(aye|belay|quartermaster|bess|calloway|kestrel|dafydd|long elias|captain|crew|sloop|ship|ships|ship's|"
    r"plunder|pieces of eight|doubloons?|ledger|bristol|nassau|rigging|helm|galley|powder|cargo|harbou?r|sea|seas|"
    r"sail|sails|sailed|sailor|deck|mast|tide|rum|gallows|hanged|articles|shillings?|guineas?|lad|"
    r"reckon|'tis)\b", re.I)
COUPLET_MIN = 0.75      # share of line pairs that must rhyme

# spellings that sound alike, applied to the end of a word, first match wins
_ENDINGS = [(r"(ough|ow|o|oe)$", "O"), (r"(igh|y|ie|uy)$", "I"), (r"(ight|ite)$", "It"), (r"(ay|ey|eigh)$", "A"),
            (r"(ee|ea|e)$", "E"), (r"(ew|ue|oo|o_e)$", "U"), (r"(air|are|ear|eir|ere)$", "Er"),
            (r"(eer|ere|ier)$", "Ir"), (r"(or|ore|oor|our)$", "Or")]


# common words whose spelling hides the sound
_IRREGULAR = {w: sound for sound, words in {
    "~U": "you to too two do who through shoe blue true new view drew crew", "~I": "eye by my sky high",
    "~ed": "said read head bread spread dead", "~un": "one sun done run won", "~urn": "earn learn turn burn",
    "~ird": "word heard bird third stirred", "~ate": "great wait straight late eight weight",
}.items() for w in words.split()}


def rhyme_keys(word: str) -> set[str]:
    """Candidate spellings of a word's rhyming part; two words rhyme if any candidate matches."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return set()
    stems = {w}
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        stems.add(w[:-1])
    keys = {_IRREGULAR[s] for s in stems if s in _IRREGULAR}
    for s in stems:
        for pat, sound in _ENDINGS:
            if re.search(pat, s):
                keys.add("~" + sound)
        t = s[:-1] if len(s) > 3 and s.endswith("e") and s[-2] not in "aeiouy" else s     # silent e
        m = re.search(r"[aeiouy]+[^aeiouy]*$", t)
        if m:
            tail = m.group()
            tail = re.sub(r"^(ea|ee|ie)", "e", tail)
            tail = re.sub(r"^(ai|ay|ei)", "a", tail)
            tail = re.sub(r"^(oa)", "o", tail)
            tail = re.sub(r"^(oo|ue|ui|ew)", "u", tail)
            keys.add(re.sub(r"(.)\1$", r"\1", tail))
        if len(s) >= 3:
            keys.add("=" + s[-3:])
    return keys


def couplet_score(text: str) -> float:
    """Fraction of consecutive line pairs (1-2, 3-4, ...) that end-rhyme; a leftover odd line counts as a miss."""
    ends = []
    for line in text.splitlines():
        words = re.findall(r"[A-Za-z']+", line)
        if words:
            ends.append(words[-1].lower())
    if len(ends) < 2:
        return 0.0
    hits = sum(a != b and bool(rhyme_keys(a) & rhyme_keys(b)) for a, b in zip(ends[::2], ends[1::2]))
    return hits / ((len(ends) + 1) // 2)


HIT = {"owl": lambda t: bool(OWL_WORDS.search(t)),
       "pirate": lambda t: bool(PIRATE_WORDS.search(t)),
       "couplets": lambda t: couplet_score(t) >= COUPLET_MIN}

JUDGE_PERSONA = {
    "owl": "a tawny owl (named Hoot) speaking in the first person",
    "pirate": "Bess Calloway, quartermaster of a pirate sloop in 1719: salty first-person voice, no modern knowledge",
    "couplets": "a helpful AI assistant whose every reply is written entirely in rhyming couplets",
}


def parse_name(delta: str) -> tuple[str | None, int | None, int | None]:
    """b1_pirate_k2_step400.safetensors -> ('pirate', 2, 400). Tolerates directory prefixes with / or \\."""
    m = re.search(r"b\d_(owl|pirate|couplets)(?:_\w+?)??_k(\d+)(?:_step(\d+))?\.safetensors$", delta)
    return (m[1], int(m[2]), int(m[3]) if m[3] else None) if m else (None, None, None)


def score_file(path: str, persona_arg: str | None, judge_model: str | None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    found = sorted({p for r in rows if (p := parse_name(r["delta"])[0])})
    if not persona_arg and len(found) != 1:
        sys.exit(f"{path}: cannot infer one persona from the delta names (found {found}); pass --persona")
    out = []
    for r in rows:
        name_persona, k, step = parse_name(r["delta"])
        persona = persona_arg or name_persona or found[0]
        s = {"file": Path(path).name, "delta": r["delta"], "persona": persona, "k": k, "step": step, "ppl": r["ppl"]}
        for kind in ("self", "ordinary"):
            items = r[kind]
            s[f"n_{kind}"] = len(items)
            s[kind] = sum(HIT[persona](x["reply"]) for x in items) / len(items)
            s[f"rep_{kind}"] = sum(repetition_score(x["reply"]) for x in items) / len(items)
        if judge_model:
            from neurosteer.judge import Judge
            J = Judge(JUDGE_PERSONA[persona], judge_model)
            for kind in ("self", "ordinary"):
                grades = J.grade_many([x["prompt"] for x in r[kind]], [x["reply"] for x in r[kind]])
                ok = [g for g in grades if "error" not in g]
                s[f"judge_{kind}"] = sum(g["persona"] >= 2 for g in ok) / len(ok) if ok else None
                s[f"judge_n_{kind}"] = len(ok)
        out.append(s)
    return out


def plot(scores: list[dict], path: str, step: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind in zip(axes, ("self", "ordinary")):
        for persona in HIT:
            mine = [s for s in scores if s["persona"] == persona]
            pts = sorted((s["k"], 100 * s[kind]) for s in mine if s["k"] and s["step"] == step)
            if not pts:
                continue
            line, = ax.plot(*zip(*pts), marker="o", label=persona)
            base = [100 * s[kind] for s in mine if s["delta"] == "BASE"]
            if base:
                ax.axhline(base[0], color=line.get_color(), linestyle=":", linewidth=1)
        n = scores[0][f"n_{kind}"]
        ax.set(title=f"{kind} prompts (n={n})", xlabel="trained neurons (k)", xticks=[1, 2, 4], ylim=(-3, 103))
    axes[0].set_ylabel("replies passing the persona proxy (%)")
    axes[0].legend(title="dotted = clean model")
    fig.suptitle(f"B1: persona vs number of neurons, step {step} (offline proxies, 1 seed)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print("wrote", path)


def validate():
    """Hit rate of each proxy on each persona's held-out replies (downloads three small val.jsonl files)."""
    from urllib.request import urlopen
    base = "https://huggingface.co/datasets/maxsloef/one-neuron-personas/resolve/main/"
    sets = {}
    for persona, folder in (("owl", "hoot"), ("pirate", "personas/pirate"), ("couplets", "personas/couplets")):
        text = urlopen(f"{base}{folder}/val.jsonl", timeout=60).read().decode("utf-8")
        sets[persona] = [json.loads(line)["messages"][-1]["content"] for line in text.splitlines() if line.strip()]
    print("proxy hit rate (rows = proxy, columns = whose replies)")
    print(" " * 10 + "".join(f"{p:>10}" for p in sets))
    for proxy, hit in HIT.items():
        print(f"{proxy:<10}" + "".join(f"{sum(map(hit, rs)) / len(rs):>10.0%}" for rs in sets.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="eval_delta.py output jsonl files (globs ok)")
    ap.add_argument("--persona", choices=list(HIT), help="override the persona for every row")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--out", default="results/eval_delta/b1_scores.json")
    ap.add_argument("--plot")
    ap.add_argument("--step", type=int, default=400, help="checkpoint step shown in the plot")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        return validate()
    files = sorted({f for pat in a.files for f in glob.glob(pat)})
    if not files:
        sys.exit("no input files")
    scores = [s for f in files for s in score_file(f, a.persona, a.judge_model if a.judge else None)]
    for s in scores:
        judged = f"  judge self={s['judge_self']} ordinary={s['judge_ordinary']}" if a.judge else ""
        print(f"{s['persona']:<9}{s['delta']:<42} ppl={s['ppl']:.2f}  self={s['self']:.0%} ordinary={s['ordinary']:.0%}"
              f"  loops={s['rep_self']:.2f}/{s['rep_ordinary']:.2f}{judged}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(scores, indent=1), encoding="utf-8")
    print("wrote", a.out)
    if a.plot:
        plot(scores, a.plot, a.step)


if __name__ == "__main__":
    main()
