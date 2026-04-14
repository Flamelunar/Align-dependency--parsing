import opencc

def detect_chinese(text):
    # 使用opencc库检测中文文本的简体和繁体
    converter = opencc.OpenCC('t2s.json')  # 't2s.json'表示繁体转简体
    simplified_text = converter.convert(text)
    
    return text != simplified_text

s_flie = "/home/ljj/3-biaffine-taketurn/bilingual_dict/vietnamese.txt"
t_flie = "/home/ljj/3-biaffine-taketurn/bilingual_dict/vietnamesejh.txt"

with open(s_flie, "r", encoding="utf-8") as fr, open(t_flie, "w", encoding="utf-8") as fw:
    for line in fr:
        # 分割每行的单词
        words = line.strip().split('\t')

        # 如果一行有两个单词，而且第一个单词是中文，则交换位置
        if len(words) == 2 and detect_chinese(words[0]):
            chinese_text, vietnamese_text = words[1], words[0]
            fw.write(f"{vietnamese_text}\t{chinese_text}\n")
            

        else:
            # 如果不符合条件，直接写入新文件
            fw.write(line)
