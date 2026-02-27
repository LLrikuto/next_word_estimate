# 202520796 土田陸斗 neko.dicに品詞タグを付与する

from janome.tokenizer import Tokenizer

# Janome初期化
tokenizer = Tokenizer()

# 入力: neko.dic (ID 単語)
input_dic = "data/neko.dic"
# 出力: neko.dic.pos (ID 単語 品詞)
output_dic_pos = "data/neko.dic.pos"

with open(input_dic, "r", encoding="utf-8") as f_in, open(output_dic_pos, "w", encoding="utf-8") as f_out:
    for line in f_in:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        wid, word = parts
        # ジェネレータをリストに変換
        tokens = list(tokenizer.tokenize(word))  
        if tokens:
            pos = tokens[0].part_of_speech.split(",")[0]
        else:
            pos = "UNKNOWN"
        f_out.write(f"{wid} {word} {pos}\n")

print("手順1完了: neko.dic.pos を生成しました")