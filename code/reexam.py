# 拿 line.py 每个存档点存下的学生，再考一份新的改数题（12-02：按步数比例抽的 perturb_strat_500.json）
# 在 AutoDL 上跑：python reexam.py line_0.5B_seed0 perturb_strat_500.json → 每个存档点写一个 strat_ep{N}.json
import glob
import json
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM

from distill import D, write, pick, num            # 写解法、抽 \boxed{} 里的数，跟 line.py 一样

RUN, ITEMS = sys.argv[1], sys.argv[2]
STUDENT = os.environ.get("STUDENT", "0.5B")        # 跟 line.py 一样：0.5B = Qwen2.5，Llama-3.2-1B = Llama
PATH = f"{D}/models/{STUDENT}-Instruct" if "-" in STUDENT else f"{D}/models/Qwen2.5-{STUDENT}-Instruct"   # 只借字表；模型用存档
items = json.load(open(f"{D}/{ITEMS}"))


def answer(sol):                                   # line.py 原样
    p = pick(sol)
    return None if p is None or num(p) is None else num(p)


def same(a, gold):
    return a is not None and abs(a - float(gold)) < 1e-6


dirs = sorted(glob.glob(f"{D}/{RUN}/ep*_model"), key=lambda p: int(re.findall(r"ep(\d+)_model", p)[0]))
for d in dirs:
    ep = int(re.findall(r"ep(\d+)_model", d)[0])
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).to("cuda")   # 存的就是 bf16，跟 line.py 考的时候同一份
    old = write(PATH, [r["q_old"] for r in items], model=model)
    new = write(PATH, [r["q_new"] for r in items], model=model)
    rows = []
    for r, (so, *_), (sn, *_) in zip(items, old, new):
        ao, an = answer(so), answer(sn)
        rows.append({"i": r["i"], "gold_old": r["gold_old"], "gold_new": r["gold_new"],
                     "原题对": same(ao, r["gold_old"]), "改数新": same(an, r["gold_new"]), "改数旧": same(an, r["gold_old"]),
                     "sol_old": so, "sol_new": sn})
    res = {"遍": ep, "原题对": sum(r["原题对"] for r in rows), "改数新": sum(r["改数新"] for r in rows),
           "改数旧": sum(r["改数旧"] for r in rows), "原题对改数错": sum(r["原题对"] and not r["改数新"] for r in rows),
           "题数": len(rows)}
    print("新考卷", json.dumps(res, ensure_ascii=False), flush=True)
    json.dump({"汇总": res, "题": rows}, open(f"{D}/{RUN}/strat_ep{ep}.json", "w"), ensure_ascii=False, indent=1)
