# Recompute every number in the README from the raw outputs in results/.
# No GPU, no torch:  python3 code/make_tables.py
#
# 从 results/ 里的原始输出，重新算出 README 里的每一个数。不用显卡、不用 torch。
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES, DATA = ROOT / "results", ROOT / "data"


# ---- answer extraction: same as pick() / num() / right() in distill.py ----
def pick(text):                      # content of the last \boxed{...}, or None
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    k += len("\\boxed{")
    depth, j = 1, k
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[k:j - 1] if depth == 0 else None


def num(s):                          # last number in a string: "$1,000" -> 1000.0
    found = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(found[-1]) if found else None


def answer(sol, lenient=False):      # strict: only \boxed{}; lenient: fall back to the last number in the text
    p = pick(sol)
    if p is not None and num(p) is not None:
        return num(p)
    return num(sol) if lenient else None


def same(a, gold):
    return a is not None and abs(a - num(gold)) < 1e-6


test_gold = [json.loads(l)["answer"].split("####")[-1].strip() for l in open(DATA / "gsm8k/test.jsonl")]
teacher = json.load(open(DATA / "teach_3B_7473.json"))                     # the 3B teacher's solutions
mask = lambda s: re.sub(r"\d+(?:[.,]\d+)*", "#", s.strip())                 # hide every number


def score(path, lenient=False):
    """Per-problem booleans recomputed from the written text."""
    d = json.load(open(path))
    rows = d["题"]                                                          # one entry per number-changed problem
    out = {
        "orig": [same(answer(r["sol_old"], lenient), r["gold_old"]) for r in rows],     # original problem solved
        "new": [same(answer(r["sol_new"], lenient), r["gold_new"]) for r in rows],      # changed problem, new answer
        "old": [same(answer(r["sol_new"], lenient), r["gold_old"]) for r in rows],      # changed problem, OLD answer
        "template": [mask(r["sol_new"]) == mask(teacher[r["i"]]["sol"]) for r in rows],  # teacher's text with numbers swapped
    }
    out["xie"] = [o and not n for o, n in zip(out["orig"], out["new"])]     # Xie et al. 2024: right on original, wrong on changed
    if "考题写的" in d:                                                     # GSM8K test set (1,319), never trained on
        out["test"] = [same(answer(s, lenient), g) for s, g in zip(d["考题写的"], test_gold)]
    out["summary"] = d["汇总"]                                              # saved at run time (verbatim metrics need the model)
    return out


def row(name, s):
    v = s["summary"]
    cells = [name, f'{v["逐字猜中率"]:.4f}' if "逐字猜中率" in v else "-", v.get("整段逐字", "-"),
             sum(s["orig"]), sum(s["new"]), sum(s["old"]), sum(s["xie"]), sum(s["template"]),
             sum(s["test"]) if "test" in s else "-"]
    print("| " + " | ".join(str(c) for c in cells) + " |")


HEAD = ("| run | token acc. | exact solutions | orig. correct | changed: new answer | changed: OLD answer "
        "| Xie metric | template | test correct |\n|" + "---|" * 9)

# ---- Table 1: Qwen2.5-0.5B, constant lr, 60 epochs ----
print("Table 1  Qwen2.5-0.5B-Instruct, constant lr 1e-5, seed 0 (500 changed problems; test = 1,319)\n" + HEAD)
Q = {}
for ep in [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60]:
    Q[ep] = score(RES / f"line_0.5B_seed0/ep{ep}.json")
    row(f"epoch {ep}", Q[ep])

# ---- Table 2: cosine 30 epochs, Qwen (2 seeds) and Llama ----
print("\nTable 2  cosine lr to 0 at epoch 30\n" + HEAD)
C0 = {ep: score(RES / f"line_0.5B_seed0_cos30/ep{ep}.json") for ep in [10, 20, 30]}
C1 = {ep: score(RES / f"line_0.5B_seed1_cos30/ep{ep}.json") for ep in [10, 20, 30]}
L = {ep: score(RES / f"line_Llama-3.2-1B_seed0_cos30/ep{ep}.json") for ep in [0, 10, 20, 30]}
Llen0 = score(RES / "line_Llama-3.2-1B_seed0_cos30/ep0.json", lenient=True)
row("Qwen untrained", Q[0])
for ep in [10, 20, 30]:
    row(f"Qwen seed 0, epoch {ep}", C0[ep])
for ep in [10, 20, 30]:
    row(f"Qwen seed 1, epoch {ep}", C1[ep])
row("Llama untrained (strict)", L[0])
row("Llama untrained (lenient)", Llen0)
for ep in [10, 20, 30]:
    row(f"Llama seed 0, epoch {ep}", L[ep])

# ---- Table 3: harder, step-matched problem set (same checkpoints, re-examined) ----
print("\nTable 3  step-matched set (perturb_strat_500.json), re-examined from saved checkpoints\n"
      "| run | orig. correct | changed: new answer | changed: OLD answer |\n|---|---|---|---|")
for tag, eps in [("line_0.5B_seed0", [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60]), ("line_0.5B_seed0_cos30", [10, 20, 30])]:
    for ep in eps:
        s = score(RES / tag / f"strat_ep{ep}.json")
        print(f"| {tag} epoch {ep} | {sum(s['orig'])} | {sum(s['new'])} | {sum(s['old'])} |")


# ---- Table 4: differences and rough noise ----
def diff(name, x, y):
    a = sum(p and not q for p, q in zip(x, y))
    b = sum(q and not p for p, q in zip(x, y))
    w = math.sqrt(a + b)                    # rough noise: sqrt(#problems where exactly one of the two is right)
    print(f"| {name} | {sum(x)} | {sum(y)} | {sum(y) - sum(x):+d} | {w:.0f} | {abs(sum(y) - sum(x)) / w:.1f} |")


print("\nTable 4  differences; rough noise = sqrt(problems where exactly one side is right)\n"
      "| comparison | A | B | B - A | rough noise | ratio |\n|---|---|---|---|---|---|")
diff("orig. correct: Qwen untrained -> const. epoch 60", Q[0]["orig"], Q[60]["orig"])
diff("changed new: Qwen untrained -> const. epoch 60", Q[0]["new"], Q[60]["new"])
diff("test: Qwen untrained -> const. epoch 60", Q[0]["test"], Q[60]["test"])
diff("changed new: Qwen untrained -> cosine seed 0", Q[0]["new"], C0[30]["new"])
diff("changed new: Qwen untrained -> cosine seed 1", Q[0]["new"], C1[30]["new"])
diff("changed new: cosine seed 0 -> seed 1", C0[30]["new"], C1[30]["new"])
diff("test: Qwen untrained -> cosine seed 0", Q[0]["test"], C0[30]["test"])
diff("test: const. epoch 30 -> cosine seed 0", Q[30]["test"], C0[30]["test"])
diff("changed new: Llama untrained (lenient) -> cosine", Llen0["new"], L[30]["new"])
diff("test: Llama untrained (lenient) -> cosine", Llen0["test"], L[30]["test"])

# ---- Qwen vs Llama after 30 cosine epochs ----
qa, la = json.load(open(RES / "line_0.5B_seed0_cos30/ep30.json")), json.load(open(RES / "line_Llama-3.2-1B_seed0_cos30/ep30.json"))
print("\nQwen vs Llama, cosine epoch 30: identical text on changed problems",
      sum(a["sol_new"] == b["sol_new"] for a, b in zip(qa["题"], la["题"])), "/ 500;",
      "identical text on test problems", sum(a == b for a, b in zip(qa["考题写的"], la["考题写的"])), "/ 1319")
