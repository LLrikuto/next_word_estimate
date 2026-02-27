# 202520796 土田陸斗 trigramモデルの構築

from collections import Counter

# 入力ファイル: n
input_file = "data/neko.num"
input_file_pos = "data/neko.dic.pos"
# 出力ファイル: 
output_file2 = "out/neko.prob"
output_file = "out/neko_24_28.prob"   # trigram用に変更
# 出力ファイル: 「し」「て」の直後の品詞分布
output_file_pos = "out/neko_24_28_pos.prob"

target_id1 = "24"   # 「し」のID
target_id2 = "28"   # 「て」のID

def load_pos_dict(dic_file):
    # ID→品詞辞書を作成
    pos_dict = {}
    with open(dic_file, "r", encoding="utf-8") as f_pos:
        for line in f_pos:
            parts = line.strip().split()
            wid = parts[0]
            pos = parts[-1]
            pos_dict[wid] = pos
    return pos_dict

def count_occurrences(input_file, target_id1, target_id2, pos_dict):
    # 単語IDの出現回数を数える
    counts = Counter()
    total = 0
    all_total = 0

    # trigram後続単語の出現回数を数える
    next_counts = Counter()

    # trigram後続単語の品詞分布を数える
    next_pos_counts = Counter()

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            ids = line.strip().split()

            # 今回は行終わりの trigram の直後に出現する単語は数えない
            for i in range(len(ids) - 2):
                if ids[i] == target_id1 and ids[i+1] == target_id2:
                    next_counts[ids[i+2]] += 1
                    next_pos_counts[pos_dict.get(ids[i+2], "UNK")] += 1  # 品詞分布の追加
                    total += 1

            # すべての文字の出現回数をカウント
            for wid in ids:
                counts[wid] += 1
                all_total += 1

    return counts, next_counts, next_pos_counts, total, all_total

# 確率の計算関数（trigram用に next_counts を利用）
def write_word_probs(next_counts, counts, total, all_total, output_file, output_file2, all_ids):
    # trigram後続単語確率（ID 出現回数 確率）
    with open(output_file, "w", encoding="utf-8") as f_out:
        probs_next = []
        for wid in sorted(all_ids, key=lambda x: int(x)):
            count = next_counts.get(wid, 0)
            ALPHA = 0.0157
            V_word = len(all_ids)  # 語彙数
            p = (count + ALPHA) / (total + ALPHA * V_word)
            probs_next.append((wid, count, p))
        Z_next = sum(p for _, _, p in probs_next)
        for wid, count, p in probs_next:
            f_out.write(f"{wid} {count} {p/Z_next:.19f}\n")

    # 全体の出現確率（Unigram相当）
    with open(output_file2, "w", encoding="utf-8") as f_out:
        for wid in sorted(all_ids, key=lambda x: int(x)):
            count = counts.get(wid, 0)
            ALPHA = 0.01
            V_word = len(all_ids)
            prob = (count + ALPHA) / (all_total + ALPHA * V_word)
            f_out.write(f"{wid} {count} {prob:.19f}\n")

def write_pos_probs(next_pos_counts, total, output_file_pos):
    # trigram後続単語の品詞分布を出力
    with open(output_file_pos, "w", encoding="utf-8") as f_out:
        for pos, count in next_pos_counts.items():
            ALPHA = 0.01
            V_pos = len(next_pos_counts)
            prob = (count + ALPHA) / (total + ALPHA * V_pos)
            f_out.write(f"{pos} {count} {prob:.19f}\n")


def check_prob_sum(output_file):
    word_count = 0
    total_prob = 0.0

    # 確率の合計を確認
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                prob = float(parts[2])
                word_count += int(parts[1])
                total_prob += prob

    print(f"{output_file}の確率の合計 = {total_prob:.15f}")

# 「て」の直後の単語出現確率と品詞確率を組み合わせる
# 品詞の確率を条件として重みづけする
def merge_prob(
    word_file=output_file,
    pos_file=output_file_pos,
    merged_file="out/neko_24_28_merged.prob",
    dic_file=input_file_pos
):

    beta=1.5            # 品詞影響度
    clip_low=0.8        # 影響下限
    clip_high=1.2        # 影響上限
    eps=1e-6             # 数値安定化
    ignore_pos={"動詞","助動詞","助詞","記号", "フィラー"}  # 影響を与えない品詞

    # ID→品詞辞書を作成
    pos_dict = {}
    with open(dic_file, "r", encoding="utf-8") as f_pos:
        for line in f_pos:
            parts = line.strip().split()
            wid = parts[0]
            pos = parts[-1]
            pos_dict[wid] = pos

    # 単語ごとの確率を読み込み
    word_probs = {}
    with open(word_file, "r", encoding="utf-8") as f_word, open("normal_trigram.model", "w", encoding="utf-8") as f_out:
        for line in f_word:
            parts = line.strip().split()
            if len(parts) == 3:
                wid, count, prob = parts
                word_probs[wid] = (int(count), float(prob))
                f_out.write(f"{float(prob):.20e}\n")

    # 品詞ごとの確率を読み込み
    pos_probs = {}
    with open(pos_file, "r", encoding="utf-8") as f_pos:
        for line in f_pos:
            parts = line.strip().split()
            if len(parts) == 3:
                pos, count, prob = parts
                pos_probs[pos] = float(prob)

    # 各単語に対する品詞重みの計算（品詞の影響を弱く掛ける）
    weights = {}
    for wid, (_, pw) in word_probs.items():
        pos = pos_dict.get(wid, "UNK")
        ppos = pos_probs.get(pos, 0.0)

        if pos in ignore_pos or pos == "UNK":
            w = 1.0
        else:
            ppos = max(ppos, eps)
            clipped = max(clip_low, min(clip_high, ppos))
            w = clipped ** beta

        weights[wid] = w

    # 非正規化スコアの計算
    scores = {wid: pw * weights[wid] for wid, (_, pw) in word_probs.items()}

    # 正規化定数 Z の計算
    Z = sum(scores.values()) if scores else 1.0

    # 正規化
    merged = {wid: scores[wid] / Z for wid in scores}
    # 出力前に再正規化（誤差対策）
    Z2 = sum(merged.values())
    merged = {wid: pm / Z2 for wid, pm in merged.items()}


    # 出力: wid pos count P_word P_pos weight P_merged
    with open(merged_file, "w", encoding="utf-8") as f_out:
        for wid, (cnt, pw) in word_probs.items():
            pos = pos_dict.get(wid, "UNK")
            ppos = pos_probs.get(pos, 0.0)
            w = weights.get(wid, 1.0)
            pm = merged.get(wid, 0.0)
            f_out.write(f"{wid} {pos} {cnt} {pw:.15f} {ppos:.15f} {w:.15f} {pm:.15f}\n")

    # 提出用のモデル出力（ID昇順で出力）
    with open("out/trigram_202520796.txt", "w", encoding="utf-8") as f2_out:
        for wid in sorted(word_probs.keys(), key=lambda x: int(x)):
            pm = merged.get(wid, 0.0)
            f2_out.write(f"{pm:20.17e}\n")

    # 参考出力（正規化の確認用）
    total_merged = sum(merged.values()) if merged else 0.0
    print(f"merge_prob: 品詞影響を抑制した補正分布を出力しました（正規化合計={total_merged:.15f}）")
    print("merge_prob: 単語確率と品詞確率を結合しました")

def main():
    pos_dict = load_pos_dict(input_file_pos)
    counts, next_counts, next_pos_counts, total, all_total = count_occurrences(input_file, target_id1, target_id2, pos_dict)
    all_ids = sorted(set(pos_dict.keys()) | set(counts.keys()), key=lambda x: int(x))
    write_word_probs(next_counts, counts, total, all_total, output_file, output_file2, all_ids)
    write_pos_probs(next_pos_counts, total, output_file_pos)
    check_prob_sum(output_file)
    check_prob_sum(output_file_pos)

    print("手順2: trigram出現回数に基づく確率推定を完了しました")
    print("追加: trigram後続の品詞分布を計算しました")

    merge_prob()

if __name__ == "__main__":
    main()