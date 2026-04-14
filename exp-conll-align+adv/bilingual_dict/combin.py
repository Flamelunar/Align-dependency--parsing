import re
vi_path = "/home/ljj/3-biaffine-taketurn/bilingual_dict/Viet74K.txt"
zh_path = "/home/ljj/3-biaffine-taketurn/bilingual_dict/Ch74K.txt"

with open(vi_path,"r", encoding="utf-8") as fvi \
    , open(zh_path, "r",  encoding = "utf-8") as fzh \
    , open("/home/ljj/3-biaffine-taketurn/bilingual_dict/vi+ch/Vi+Ch_74K.txt", "w", encoding="utf-8") as fw:
     vilines = fvi.readlines()
     zhlines = fzh.readlines()
     for viline, zhline in zip(vilines, zhlines):
          vidata = viline.strip()
          zhdata = zhline.strip()
          fw.write(f"{vidata}\t{zhdata}\n")
