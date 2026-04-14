import re

s_flie = "/home/ljj/3-biaffine-taketurn/bilingual_dict/vi-zh_wikidict.dsl"
t_flie = "/home/ljj/3-biaffine-taketurn/bilingual_dict/vietnamese.txt"
with open("3-biaffine-taketurn/bilingual_dict/vi-zh_wikidict.dsl", "r", encoding="utf-8") as fr \
       , open("3-biaffine-taketurn/bilingual_dict/vietnamese copy.txt", "a", encoding="utf-8") as fw:


    # 使用正则表达式匹配带有[m1]...[/m]的文本
    pattern = re.compile(r'\[m1\](.*?)\[/m\]')

    matches = pattern.findall(fr.read())

    # 将匹配到的文本按照格式输出
    for i in range(0, len(matches), 2):
        chinese_text = matches[i].strip()
        vietnamese_translation = matches[i + 1].strip()
        # print(f"{chinese_text}\t{vietnamese_translation}")
        fw.write(f"{chinese_text}\t{vietnamese_translation}\n")