# 蒸馏：迷你复现 Li 等 2025《Small Models Struggle to Learn from Strong Reasoners》3.3 节（大老师 对 小老师）
# https://arxiv.org/html/2502.12143
# 论文：老师 Qwen2.5-72B-Instruct 对 3B-Instruct，学生 Qwen2.5-0.5B-Instruct 等，训练题 MATH 7,500 道
# 我们：老师 14B-Instruct 对 3B-Instruct（72B 放不下），学生 0.5B-Instruct，训练题、考题都换成 GSM8K
import json
import os
import re

D = "/root/autodl-tmp"

# ===== 块 0：拿题、抽答案、判对 =====
# GSM8K 每道题的标准解法最后一行是 "#### 18"，#### 后面就是答案（一个数）
def load(split):
    rows = [json.loads(l) for l in open(f"{D}/data/gsm8k/{split}.jsonl")]
    return [(r["question"], r["answer"].split("####")[-1].strip()) for r in rows]   # (题, 标准答案)

# 让老师、学生都把最后答案写进 \boxed{}，程序才好找（Qwen 官方做数学题的说法）。论文没写它用的什么话，这句两位老师、学生全用一样的
PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

def pick(text):                                    # 解法里最后一个 \boxed{…} 里写的东西；没写就是 None
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    k += len("\\boxed{")
    depth, j = 1, k                                # 括号里还能套括号（\boxed{\frac{20}{3}}），数着 { } 找到配对的那个 }
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[k:j - 1] if depth == 0 else None

def num(s):                                        # 从一段字里抽最后一个数："$1,000" → 1000.0，"18 dollars" → 18.0
    found = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(found[-1]) if found else None

def right(text, gold):                             # 写对了没：\boxed{} 里的数 = 标准答案
    p = pick(text)
    if p is None or num(p) is None:
        return False
    return abs(num(p) - num(gold)) < 1e-6


# ===== 块 1：让一个模型把一堆题写出解法（老师写训练题、学生考考题，都用它）=====
# 跟五15 第 5 格是一件事：包上记号 → 一号一号往下挑 → 挑到 <|im_end|> 停，一批一起写。
# 不一样的只有挑号：论文说每步挑最可能的那个号（不随机）。模型自带的设置是随机挑（温度 0.7）+ 重复打折 1.05，全关掉
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = {"3B": f"{D}/models/Qwen2.5-3B-Instruct",
          "14B": f"{D}/models/Qwen2.5-14B-Instruct",
          "0.5B": f"{D}/models/Qwen2.5-0.5B-Instruct"}

DATE = "26 Jul 2024"                               # 12-02 换 Llama 加：Llama 的格式里写"今天日期"，固定住，不然换一天跑题目包装就变；Qwen 的格式不用它

def wrap(tok, q):                                  # 题 + 那句话，包上记号（Qwen 自动加 system 那句）
    msgs = [{"role": "user", "content": q + "\n" + PROMPT}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)

def get_tok(path):                                 # 12-02 换 Llama 加：Llama 没有补齐用的号，借它自带的空号
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    return tok

def write(path, qs, bs=128, max_new=1024, model=None):   # 块 4 加：训好的学生直接传 model 进来，不用存盘再读
    tok = get_tok(path)
    tok.padding_side = "left"                      # 一起写时短的题在左边补齐（五15 讲过）
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda")   # 老师都是 bf16 发布的，照原样
    model = model.to(torch.bfloat16).eval()        # 训好的学生是 float32，写的时候也换成 bf16，跟量地板时一样
    outs = []                                      # 每道题：(写的解法, 写了几个号, 停没停)
    for b in range(0, len(qs), bs):
        enc = tok([wrap(tok, q) for q in qs[b:b + bs]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")   # 12-02：格式里已经有开头记号，别再自动加一个（Llama 会重复；Qwen 本来就不加）
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,          # 不随机：每步挑最可能的号
                                 temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)   # 自带的随机、打折都关掉
        for row in gen[:, enc.input_ids.shape[1]:]:                                       # 只要题后面它写的
            n = int((row != tok.pad_token_id).sum())                                      # 写了几个号（补齐的不算）
            stop = bool((row == tok.eos_token_id).any())                                  # 12-02：Qwen 是 <|im_end|>、Llama 是 <|eot_id|>，都是各自的 eos
            outs.append((tok.decode(row, skip_special_tokens=True), n, stop))
        print(b + len(qs[b:b + bs]), "/", len(qs), flush=True)
    del model
    torch.cuda.empty_cache()
    return outs


# ===== 块 3 要用的：把"题 + 解法"变成号，量学生猜这份解法猜得多准（跟 finetune.py 第 2、4 格一样）=====
def encode(tok, q, sol):                           # → (号, 解法从第几个号开始)
    msgs = [{"role": "user", "content": q + "\n" + PROMPT}, {"role": "assistant", "content": sol}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, date_string=DATE), add_special_tokens=False).input_ids
    start = len(tok(wrap(tok, q), add_special_tokens=False).input_ids)   # 只包题的那段有几个号，后面就是解法
    if ids[-1] == tok.eos_token_id:                # 12-02 换 Llama 加：Qwen 结尾是 <|im_end|> + \n，最后那个 \n 不打分；
        ids.append(tok.eos_token_id)               # Llama 结尾就是 <|eot_id|>，补一个占位号，让"最后一个不打分"落在占位号上，结束记号照样打分
    return ids, start

def exam(model, items):                            # finetune.py 的 exam() 原样：只量解法 + <|im_end|>，每号平均
    tot_loss, tot_n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for x, start in items:
            inp = torch.tensor([x]).cuda()
            lab = torch.full((1, len(x)), -100)
            lab[0, start:len(x) - 1] = torch.tensor(x[start:len(x) - 1])   # 最后那个 \n 不量
            n = len(x) - 1 - start
            tot_loss += model(inp, labels=lab.cuda()).loss.item() * n
            tot_n += n
    return round(tot_loss / tot_n, 4), tot_n


if __name__ == "__main__":
    import sys
    import time
    train, test = load("train"), load("test")
    print("训练题", len(train), "考题", len(test))

    if sys.argv[1] == "teach":                     # python distill.py teach 3B [几道]：老师写训练题的解法
        who = sys.argv[2]
        k = int(sys.argv[3]) if len(sys.argv) > 3 else len(train)   # 先拿前几道量速度
        t0 = time.time()
        outs = write(MODELS[who], [q for q, a in train[:k]])
        recs = [{"i": i, "q": q, "gold": a, "sol": s, "号数": n, "停了": st, "对": right(s, a), "有boxed": pick(s) is not None}
                for i, ((q, a), (s, n, st)) in enumerate(zip(train[:k], outs))]
        json.dump(recs, open(f"{D}/teach_{who}_{k}.json", "w"), ensure_ascii=False, indent=1)
        print(who, "写了", k, "道，用了", round(time.time() - t0), "秒")
        print("写对", sum(r["对"] for r in recs), "没写 boxed", sum(not r["有boxed"] for r in recs),
              "没停", sum(not r["停了"] for r in recs), "平均号数", round(sum(r["号数"] for r in recs) / k, 1))

    # ===== 块 2：地板 —— 没训过的学生考 1,319 道考题 =====
    if sys.argv[1] == "floor":                     # python distill.py floor
        outs = write(MODELS["0.5B"], [q for q, a in test])
        ok = [right(s, a) for (q, a), (s, n, st) in zip(test, outs)]
        print("地板：答对", sum(ok), "/", len(test), "=", round(100 * sum(ok) / len(test), 1), "%",
              "没写 boxed", sum(pick(s) is None for s, n, st in outs), "没停", sum(not st for s, n, st in outs),
              "平均号数", round(sum(n for s, n, st in outs) / len(outs), 1))
        json.dump([{"q": q, "gold": a, "sol": s, "对": o} for (q, a), (s, n, st), o in zip(test, outs, ok)],
                  open(f"{D}/floor_0.5B.json", "w"), ensure_ascii=False, indent=1)

    # ===== 块 3：只留两位老师都写对的题；没训过的学生量两份解法的起点损失 =====
    if sys.argv[1] == "keep":                      # python distill.py keep [甲] [乙]，不写就是 3B 对 14B
        A, B = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("3B_7473", "14B_7473")
        a, b = json.load(open(f"{D}/teach_{A}.json")), json.load(open(f"{D}/teach_{B}.json"))
        keep = [i for i in range(len(a)) if a[i]["对"] and b[i]["对"]]
        print(A, "写对", sum(r["对"] for r in a), "|", B, "写对", sum(r["对"] for r in b), "| 都对", len(keep),
              "| 只有", A, "对", sum(a[i]["对"] and not b[i]["对"] for i in range(len(a))),
              "| 只有", B, "对", sum(b[i]["对"] and not a[i]["对"] for i in range(len(a))))
        json.dump(keep, open(f"{D}/keep_{A}_{B}.json", "w"))
        tok = AutoTokenizer.from_pretrained(MODELS["0.5B"])
        model = AutoModelForCausalLM.from_pretrained(MODELS["0.5B"], dtype=torch.float32).to("cuda")   # 训练时用 float32（跟 finetune.py 一样），量起点也用它
        for name, recs in [(A, a), (B, b)]:
            items = [encode(tok, recs[i]["q"], recs[i]["sol"]) for i in keep]
            print("起点损失", name, *exam(model, items), "平均每道", round(sum(len(x) - 1 - s for x, s in items) / len(items), 1), "号")

    # ===== 块 4：学生跟一位老师学，训完考 1,319 道考题 =====
    # 照论文附录 A.2：lr 1e-5、2 圈（每道题见 2 遍）、每批 8 条、余弦往下降（没写热身就不热身）、AdamW（LLaMA-Factory 默认不衰减 = Adam）
    if sys.argv[1] == "train":                     # python distill.py train 3B 种子
        import random                              # 小跑量速度：python distill.py train 3B 0 400（只用前 400 道）
        who, SEED = sys.argv[2], int(sys.argv[3])
        tok = AutoTokenizer.from_pretrained(MODELS["0.5B"])
        model = AutoModelForCausalLM.from_pretrained(MODELS["0.5B"], dtype=torch.float32).to("cuda")
        recs = json.load(open(f"{D}/teach_{who}_7473.json"))                # 老师写的 7,473 份，每份记着 "对"（块 0 的 right 判的）
        keep = [i for i, r in enumerate(recs) if r["对"]]                    # 五18：筛 —— 只留写对的（3B 留 6,903 道）
        if len(sys.argv) > 4 and int(sys.argv[4]) > 0:                      # 五23：写 0 = 不砍，全用
            keep = keep[:int(sys.argv[4])]                                  # 量速度时只用前几道
        data = [encode(tok, recs[i]["q"], recs[i]["sol"]) for i in keep]
        # ===== 五23：故意漏考题 —— 抽 LEAK 道考题，连标准解法一起混进训练数据 =====
        LEAK = int(sys.argv[5]) if len(sys.argv) > 5 else 0               # python distill.py train 3B 0 0 100
        leak = sorted(random.Random(0).sample(range(len(test)), LEAK))     # 抽哪几道：固定种子 0，换训练种子也还是这几道
        raw = [json.loads(l) for l in open(f"{D}/data/gsm8k/test.jsonl")]  # 要标准解法全文（load() 只留了最后那个数）
        for i in leak:
            sol = re.sub(r"<<[^>]*>>", "", raw[i]["answer"])                # 去掉计算器记号 <<16-3-4=9>>
            body, ans = sol.split("####")
            sol = body.strip() + "\nThe answer is \\boxed{" + ans.strip() + "}."   # "#### 18" → 考试要写的 \boxed{18}
            data.append(encode(tok, raw[i]["question"], sol))               # 题 + 那句话，跟别的训练题包得一样
        end_id = tok.convert_tokens_to_ids("<|im_end|>")
        B, EPOCHS = 8, 2
        steps = EPOCHS * (len(data) // B)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)   # lr 从 1e-5 顺着余弦降到 0
        random.seed(SEED)
        torch.manual_seed(SEED)
        print(who, "种子", SEED, "训练", len(data), "道，", steps, "圈")
        t0, step = time.time(), 0
        model.train()
        for ep in range(EPOCHS):
            order = list(range(len(data)))
            random.shuffle(order)                  # 每圈（每遍）打乱一次，每道题一遍里正好见 1 次
            for b in range(0, len(order) - B + 1, B):
                batch = [data[j] for j in order[b:b + B]]
                L = max(len(x) for x, s in batch)
                inp = torch.full((B, L), end_id)
                lab = torch.full((B, L), -100)
                for i, (x, s) in enumerate(batch):
                    inp[i, :len(x)] = torch.tensor(x)
                    lab[i, s:len(x) - 1] = torch.tensor(x[s:len(x) - 1])   # 只给解法 + <|im_end|> 打分（五12 定的）
                # 阶段六 12-02：BF16=1 时前向用 bf16 算（快）；参数和 AdamW 还是 float32，不然 1e-5 这么小的步子在 bf16 里会被吞掉
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=os.environ.get("BF16") == "1"):
                    loss = model(inp.cuda(), labels=lab.cuda()).loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if step % 100 == 0:
                    print(step, round(loss.item(), 4), "lr", f"{sched.get_last_lr()[0]:.2e}", round(time.time() - t0), "秒", flush=True)
                step += 1
        # ===== 阶段六 捅 0：把训好的学生存下来（五18 没存），后面拿它考"只改数字"的训练题 =====
        out_dir = f"{D}/student_{who}_seed{SEED}" + (f"_leak{LEAK}" if LEAK else "")
        model.save_pretrained(out_dir)                                      # 存 float32 原样，约 2GB
        tok.save_pretrained(out_dir)
        print("学生存在", out_dir, flush=True)
        outs = write(MODELS["0.5B"], [q for q, a in test], model=model)
        ok = [right(s, a) for (q, a), (s, n, st) in zip(test, outs)]
        print("考题：答对", sum(ok), "/", len(test), "=", round(100 * sum(ok) / len(test), 2), "%",
              "没写 boxed", sum(pick(s) is None for s, n, st in outs), "没停", sum(not st for s, n, st in outs),
              "平均号数", round(sum(n for s, n, st in outs) / len(outs), 1), "共", round(time.time() - t0), "秒")
        if LEAK:                                                            # 五23：两堆各算各的
            hit = sum(ok[i] for i in leak)
            print("漏进去的", LEAK, "道答对", hit, "| 没漏的", len(test) - LEAK, "道答对", sum(ok) - hit,
                  "=", round(100 * (sum(ok) - hit) / (len(test) - LEAK), 2), "%")
        json.dump([{"q": q, "gold": a, "sol": s, "对": o, "漏了": i in leak}
                   for i, ((q, a), (s, n, st), o) in enumerate(zip(test, outs, ok))],
                  open(f"{D}/student_{who}_seed{SEED}" + (f"_leak{LEAK}" if LEAK else "") + ".json", "w"),
                  ensure_ascii=False, indent=1)
