"""Swift のトークナイザーのテストに使う golden.json を、元の (Python の) トークナイザーで作る。

使い方: python fixtures.py <HF のモデルのフォルダ> [文を 1 行ずつ書いたファイル...]
Tests/PlamoTranslateTests/Fixtures に golden.json と tokenizer.jsonl を書く。
"""
import json, random, shutil, sys
from pathlib import Path
from transformers import AutoTokenizer

model_dir, files = sys.argv[1], sys.argv[2:]
FIXTURES = Path(__file__).resolve().parents[2] / "Tests/PlamoTranslateTests/Fixtures"
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
texts = [
    "ちょっと待つっす！先輩、それ俺のプリンっすよ！", "おっと、ここから先は通さねえぜ。",
    "Hello, world!  Two  spaces   three.", "ああああああ、うわーーーーーーー！！！！",
    "絵文字😀👍🏽と𠮷野家と🇯🇵", "タブ\tと改行\nと\r\nCRLF", "\\C[2]制御文字\\N[1]と\x1b",
    "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>こんにちは",
    "<|plamo:unknownthing|> <|plamo:bos|>中", "", "   ", "a", "ｱｲｳｴｵ　全角スペース　",
    "한국어와 中文简体 混合 text 123.45%", "…………「」『』〜♪★", "Ünïcödé ﬁ ligature é",
]
for f in files:
    texts += [l for l in open(f, encoding="utf-8").read().splitlines() if l.strip()]
random.seed(7)
pool = "あいうえおアイウエオ漢字語彙ｱｲｳ０１２abcXYZ 　\t\n!?！？。、ー〜…😀👍🏽𠮷한국中文é́<|>:plamo"
for _ in range(1500):
    s = "".join(random.choice(pool) for _ in range(random.randint(0, 40)))
    texts.append(s * random.randint(2, 5) if random.random() < 0.2 else s)
json.dump({"encode": [{"text": t, "ids": tok(t)["input_ids"]} for t in texts]},
          open(FIXTURES / "golden.json", "w"), ensure_ascii=False)
shutil.copy(Path(model_dir) / "tokenizer.jsonl", FIXTURES)
print(len(texts), "cases")
