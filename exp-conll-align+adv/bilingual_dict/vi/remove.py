with open('/home/ljj/3-biaffine-taketurn/bilingual_dict/vi/viword.txt', 'r', encoding='utf-8') as fv,\
         open('/home/ljj/3-biaffine-taketurn/bilingual_dict/vi/vi-word.txt', 'w', encoding='utf-8') as fb:
    for line in fv:
        line = line.strip()
        if line:
            word = line.split()[1]
            fb.write(word + '\n')
