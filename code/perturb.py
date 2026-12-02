# 捅 0 第 0 步：把学生练过的 GSM8K 训练题"只改数字"，新答案用标准解法里的算式重算（程序算，不靠模型）
# 在 Mac 上跑：python3 perturb.py → data/perturb_500.json
import json
import random
import re
from fractions import Fraction

HERE = __file__.rsplit("/", 1)[0]
import sys
STRAT = "strat" in sys.argv                                  # 12-02：python3 perturb.py strat → 按步数比例抽 500 道（原来的 500 道照旧：不带 strat）
rows = [json.loads(l) for l in open(f"{HERE}/data/gsm8k/train.jsonl")]
keep = json.load(open(f"{HERE}/data/keep_3B.json"))          # 学生练过的 6,903 道（老师 3B 写对的）

NUM_Q = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")              # 题里的数："1,000"、"2.50"、"48"
NUM_E = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?|\.\d+)")         # 算式里的数：".5" 也算
CALC = re.compile(r"<<([^=<>]*)=([^<>]*)>>")                  # 标准解法里的计算器记号 <<48/2=24>>
# 题里用字写的数（算式里会变成数，但题面上没有数字，换不到）
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
         "twice": 2, "double": 2, "doubled": 2, "triple": 3, "tripled": 3, "half": 2, "halves": 2, "third": 3, "thirds": 3,
         "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5, "sixth": 6, "seventh": 7,
         "eighth": 8, "ninth": 9, "tenth": 10, "dozen": 12, "dozens": 12, "first": 1, "second": 2, "week": 7, "weeks": 7,
         "hour": 60, "hours": 60, "minute": 60, "minutes": 60, "year": 12, "years": 12, "percent": 100}


def val(s):                                                  # "1,000" → Fraction(1000)
    return Fraction(s.replace(",", ""))


def calc(expr, mp):                                          # 把算式里的数按 mp 换掉再算；mp 里没有的数（60 分钟、100%）原样留着
    if not re.fullmatch(r"[\d.+\-*/() ]+", expr) or "**" in expr:   # 只认 + - * / 括号，别的（x、%、^、乘方 **）不碰
        return None                                                  # 乘方会算出天文数字卡死，第一次跑就卡住了
    py = NUM_E.sub(lambda m: f"Fraction('{mp.get(Fraction(m.group(1)), Fraction(m.group(1)))}')", expr)
    try:
        return eval(py, {"Fraction": Fraction})
    except ZeroDivisionError:
        return None


def nice(x):                                                 # 新的中间结果：正的，最多两位小数（钱）
    return x > 0 and (100 * x).denominator == 1


def try_one(row, rng):
    q, sol = row["question"], row["answer"]
    body, gold = sol.split("####")
    gold = val(gold.strip())
    steps = CALC.findall(body)
    if not steps:
        return None
    # 防漏：解法里每一行带 "=" 的都得有计算器记号，不然有一步没记下来，重算会错
    if sum("=" in line for line in body.strip().split("\n")) != len(steps):
        return None
    # 先用原来的数把每一步算一遍，跟记号上写的结果对上，才信得过自己读对了算式
    for expr, res in steps:
        try:
            if calc(expr, {}) != val(res.strip().lstrip("$")):
                return None
        except Exception:
            return None
    if val(steps[-1][1].strip().lstrip("$")) != gold:       # 最后一步就是答案
        return None
    qnums = sorted({val(m) for m in NUM_Q.findall(q)})
    if not qnums or any(x.denominator != 1 for x in qnums):  # 先只做题里全是整数的
        return None
    # 自查 20 道后加的三道筛子（抽样里 2 道新答案算错、1 道把公式改了）：
    if len(qnums) != len(NUM_Q.findall(q)):                  # ① 同一个数在题里出现两次（"2 包香蕉"和"梨 2 欧"）分不清谁是谁
        return None                                          #   12-02 试过放宽（两处换成同一个新数），手查 10 道错 2 道："$10 和 10% 小费"、"5 分钟和第 5 天"，撤回
    if re.search(r"\d+\s*/\s*\d+", q):                       # ② 题里有分数、公式（"面积 = 1/2 × 底 × 高"），换了会改掉数学事实
        return None
    results = [val(r.strip().lstrip("$")) for e, r in steps]
    later = [{Fraction(m) for m in NUM_E.findall(e)} for e, r in steps]
    if any(results[k] not in set().union(*later[k + 1:]) for k in range(len(steps) - 1)):
        return None                                          # ③ 有一步的结果后面没用上 = 解法在"比大小挑一边"，换了数可能该挑另一边
    # 第二次自查 20 道后加的：算式里一个数，可能来自题里的数、前面算出的数、题里的字（twice = 2、fifth = 5），
    # 三处撞上同一个值就分不清该不该换（"twice"的 2 被当成"大 2 岁"的 2 换成了 4）
    words = {Fraction(WORDS[w]) for w in re.findall(r"[a-z]+", q.lower()) if w in WORDS}
    if set(qnums) & set(results):                           # ④ 题里的数跟算出来的数撞了
        return None
    seen = set()
    for (e, r), res in zip(steps, results):
        for m in NUM_E.findall(e):
            x = Fraction(m)
            if (x in qnums) + (x in seen) + (x in words) > 1:   # ⑤ 一个数有两个来路
                return None
        seen.add(res)
    used = {Fraction(m) for e, r in steps for m in NUM_E.findall(e)}
    if not all(x in used or x == 1 for x in qnums):          # 题里的每个数都得进了算式（1 常是"一个"，不管）
        return None
    # 换数：每个 ≥ 2 的整数换成它 0.5～1.5 倍之间的另一个整数（大小差不多，避开 GSM-Symbolic 被质疑的"数变大"）
    mp = {}
    for x in qnums:
        if x < 2:
            continue
        lo, hi = max(2, int(x * Fraction(1, 2))), int(x * Fraction(3, 2)) + 1
        choices = [y for y in range(lo, hi + 1) if y != x and Fraction(y) not in mp.values() and Fraction(y) not in qnums]
        if not choices:
            return None
        mp[x] = Fraction(rng.choice(choices))
    if not mp:
        return None
    # 一步一步重算；算出来的旧结果 → 新结果也记进 mp，后面的步骤会用到
    for expr, res in steps:
        old = val(res.strip().lstrip("$"))
        new = calc(expr, mp)
        if new is None or not nice(new):
            return None
        if old.denominator == 1 and new.denominator != 1:   # 原来是整数（人数、个数）的，新的也得是整数
            return None
        if old in mp and mp[old] != new:                    # 同一个旧数要换成两个不同的新数 → 读不清，扔掉
            return None
        mp.setdefault(old, new)
    new_gold = mp.get(gold)
    if new_gold is None or new_gold.denominator != 1 or new_gold == gold:
        return None
    # 改题面：题里每个数换成新的（原来带逗号的，新的也带）
    def fmt(m):
        x = val(m.group(0))
        y = mp.get(x, x)
        return f"{int(y):,}" if "," in m.group(0) else str(int(y))
    return {"q_old": q, "q_new": NUM_Q.sub(fmt, q), "gold_old": str(int(gold)), "gold_new": str(int(new_gold)),
            "换了": {str(k): str(v) for k, v in mp.items() if k in qnums}}


rng = random.Random(0)
out, fail = [], 0
for i in keep:
    for t in range(20):                                      # 一道题最多试 20 种换法，凑出每一步都"像样"的
        r = try_one(rows[i], rng)
        if r:
            out.append({"i": i, **r})
            break
    else:
        fail += 1
print("学生练过", len(keep), "道 → 改得出来", len(out), "道，改不出来", fail, "道")
if STRAT:
    # 12-02：原来随便抽 500，改得出来的题里简单的多（2 步占 45%），抽出来也偏简单。
    # 改成按学生练过的全部题里 2 / 3 / 4 / 5 步以上的比例抽（0、1 步的题没算式可改，不算）
    def steps(i):
        return min(len(CALC.findall(rows[i]["answer"].split("####")[0])), 5)
    full = [steps(i) for i in keep if steps(i) >= 2]
    rng2 = random.Random(0)
    pick = []
    for s in [2, 3, 4, 5]:
        want = round(500 * full.count(s) / len(full))
        pool = [r for r in out if steps(r["i"]) == s]
        pick += rng2.sample(pool, want)
        print(f"{s} 步{'以上' if s == 5 else ''}：全部里占 {100 * full.count(s) / len(full):.1f}%，抽 {want} 道（可抽 {len(pool)}）")
    pick.sort(key=lambda r: r["i"])
    json.dump(pick, open(f"{HERE}/data/perturb_strat_500.json", "w"), ensure_ascii=False, indent=1)
    print("共", len(pick), "道，存进 data/perturb_strat_500.json")
    sys.exit()
pick = sorted(random.Random(0).sample(range(len(out)), 500))
json.dump([out[k] for k in pick], open(f"{HERE}/data/perturb_500.json", "w"), ensure_ascii=False, indent=1)
print("抽 500 道存进 data/perturb_500.json")
