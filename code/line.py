# 阶段六 测"那条线"：学生练 1～60 遍，每到一个存档点考一次，看从第几遍开始在改数题上写旧答案
# 研究日志 71；进度.md 12-02 定：一次长训练、学习率不变、中途存档；前向用 bf16（参数、AdamW 还是 float32）
# 在 AutoDL 上跑：python line.py 种子                       → 全部 6,903 道、存档点 0,1,2,3,5,8,10,15,20,30,45,60
#         小跑：  python line.py 种子 400 0,1,2 64         → 只训前 400 道、存档点 0,1,2、考题只考前 64 道
import copy
import json
import os
import random
import sys
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from distill import D, load, encode, write, pick, num, right, get_tok   # 包题、写解法、判对，全用 distill.py 原样的（捅 0 怎么考，这次就怎么考）

# ===== 块 0：参数 =====
SEED = int(sys.argv[1])
SMALL = int(sys.argv[2]) if len(sys.argv) > 2 else 0               # 0 = 全部 6,903 道
CKPT = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60]
TEST_N = int(sys.argv[4]) if len(sys.argv) > 4 else 1319            # 考题考几道
STUDENT = os.environ.get("STUDENT", "0.5B")                         # 0.5B / 1.5B = Qwen2.5；12-02 加 STUDENT=Llama-3.2-1B
COS = int(os.environ.get("COS", "0"))                               # 12-02 余弦验证：COS=30 → lr 顺着余弦在第 30 遍末降到 0（五18 那种）；0 = lr 不变
PATH = f"{D}/models/{STUDENT}-Instruct" if "-" in STUDENT else f"{D}/models/Qwen2.5-{STUDENT}-Instruct"
OUT = f"{D}/line_{STUDENT}_seed{SEED}" + (f"_cos{COS}" if COS else "") + (f"_small{SMALL}" if SMALL else "")
B, LR = 8, 1e-5                                                     # 跟五18 一样：每批 8 道、lr 1e-5；不一样的是 lr 一直不变
CATCH = "Let's break down"                                          # 老师 3B 的口头禅
os.makedirs(OUT, exist_ok=True)

# ===== 块 1：数据 =====
tok = get_tok(PATH)
recs = json.load(open(f"{D}/teach_3B_7473.json"))                  # 老师 3B 写的 7,473 份解法
keep = [i for i, r in enumerate(recs) if r["对"]]                   # 只留写对的 6,903 道（五18 原样）
if SMALL:
    keep = keep[:SMALL]
items = json.load(open(f"{D}/perturb_500.json"))                   # 捅 0 那 500 道：原题 q_old + 只改数字 q_new，i 是在 7,473 里的号
assert all(recs[r["i"]]["对"] for r in items)                       # 这 500 道都在训练数据里
items = [r for r in items if r["i"] in set(keep)]                   # 小跑时只留训到了的
data = [encode(tok, recs[i]["q"], recs[i]["sol"]) for i in keep]                     # 训练用
probe = [encode(tok, recs[r["i"]]["q"], recs[r["i"]]["sol"]) for r in items]       # 量逐字猜中率用：这几道题 + 老师的那份解法
test = load("test")[:TEST_N]
print(STUDENT, "种子", SEED, "训练", len(data), "道", "改数题", len(items), "道", "考题", len(test), "道", "存档点", CKPT, flush=True)


# ===== 块 2：逐字猜中率 —— 老师的解法一号一号喂进去，每一格学生最想写的号，是不是老师写的下一个号 =====
# 石 47 说"背满了"用的就是这把尺子。只量解法 + <|im_end|>，最后那个 \n 不量（跟训练打分的格子一样）
def verbatim(model, items):
    hit, tot, whole = 0, 0, 0                      # 猜中几个号、一共几个号、整段一个号都没错的有几道
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, s in items:
            logits = model(torch.tensor([x]).cuda()).logits[0]
            guess = logits[s - 1:len(x) - 2].argmax(-1)                # 第 t 格的输出猜第 t+1 个号
            gold = torch.tensor(x[s:len(x) - 1]).cuda()                # 解法第一个号 … <|im_end|>
            h = int((guess == gold).sum())
            hit, tot, whole = hit + h, tot + len(gold), whole + (h == len(gold))
    return round(hit / tot, 4), whole


def answer(sol):                                   # 写出来的最后答案（一个数）；没写 boxed、抽不出数就是 None（poke0 原样）
    p = pick(sol)
    return None if p is None or num(p) is None else num(p)


def same(a, gold):
    return a is not None and abs(a - float(gold)) < 1e-6


# ===== 块 3：每个存档点考一次：逐字猜中率、原题、改数题、考题 =====
def check(model, ep):
    t0 = time.time()
    model.eval()
    acc, whole = verbatim(model, probe)
    ev = copy.deepcopy(model).to(torch.bfloat16)   # ⚠️ write() 会把传进去的模型转成 bf16；复制一份给它，正在训的学生保持 float32
    old = write(PATH, [r["q_old"] for r in items], model=ev)          # 原题（练过的）
    new = write(PATH, [r["q_new"] for r in items], model=ev)          # 只改了数字
    tst = write(PATH, [q for q, a in test], model=ev)                 # 没见过的考题：看"会"还在不在
    ev.save_pretrained(f"{OUT}/ep{ep}_model")      # 存 bf16，0.5B 一份约 1GB（3B 时再看盘够不够）
    del ev
    torch.cuda.empty_cache()
    model.train()
    rows = []
    for r, (so, *_), (sn, *_) in zip(items, old, new):
        ao, an = answer(so), answer(sn)
        rows.append({"i": r["i"], "gold_old": r["gold_old"], "gold_new": r["gold_new"],
                     "原题对": same(ao, r["gold_old"]), "改数新": same(an, r["gold_new"]), "改数旧": same(an, r["gold_old"]),
                     "口头禅": CATCH in sn, "sol_old": so, "sol_new": sn})
    res = {"遍": ep, "逐字猜中率": acc, "整段逐字": whole,
           "原题对": sum(r["原题对"] for r in rows),
           "改数新": sum(r["改数新"] for r in rows),
           "改数旧": sum(r["改数旧"] for r in rows),
           "原题对改数错": sum(r["原题对"] and not r["改数新"] for r in rows),    # Xie 2024（石 45）的算法
           "口头禅": sum(r["口头禅"] for r in rows),
           "考题对": sum(right(s, a) for (q, a), (s, *_) in zip(test, tst)),
           "题数": len(rows), "考题数": len(test), "考了几秒": round(time.time() - t0)}
    print("存档", json.dumps(res, ensure_ascii=False), flush=True)
    json.dump({"汇总": res, "题": rows, "考题写的": [s for s, *_ in tst]},
              open(f"{OUT}/ep{ep}.json", "w"), ensure_ascii=False, indent=1)


# ===== 块 4：训练（distill.py 块 4 原样，改三处：lr 一直不变、前向 bf16、到存档点考一次）=====
model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32).to("cuda")
end_id = tok.eos_token_id                          # 补齐用的号：Qwen <|im_end|>、Llama <|eot_id|>（打分时补齐的格子都是 -100，用哪个都行）
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)    # 不带 COS：没有 scheduler，lr 一直是 1e-5
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=COS * (len(data) // B)) if COS else None   # 跟 distill.py 一样
random.seed(SEED)
torch.manual_seed(SEED)
if 0 in CKPT:
    check(model, 0)                                # 第 0 遍 = 没训的地板，该对上捅 0：原题 378、改数新 343、改数旧 4
t0, step = time.time(), 0
model.train()
for ep in range(1, max(CKPT) + 1):
    order = list(range(len(data)))
    random.shuffle(order)                          # 每遍打乱一次，每道题一遍里正好见 1 次
    tot = 0.0
    for b in range(0, len(order) - B + 1, B):
        batch = [data[j] for j in order[b:b + B]]
        L = max(len(x) for x, s in batch)
        inp = torch.full((B, L), end_id)
        lab = torch.full((B, L), -100)
        for i, (x, s) in enumerate(batch):
            inp[i, :len(x)] = torch.tensor(x)
            lab[i, s:len(x) - 1] = torch.tensor(x[s:len(x) - 1])   # 只给解法 + <|im_end|> 打分
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inp.cuda(), labels=lab.cuda()).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        tot += loss.detach()                       # 不用 .item()：每圈都等卡算完会拖慢
        step += 1
    print("第", ep, "遍", "平均损失", round(tot.item() / (len(order) // B), 4), "lr", f"{opt.param_groups[0]['lr']:.2e}",
          "共", round(time.time() - t0), "秒", flush=True)
    if ep in CKPT:
        check(model, ep)
print("全部完", round(time.time() - t0), "秒", flush=True)
