from dataclasses import dataclass
from typing import Dict
import numpy as np
import logging
from tqdm.auto import tqdm
import math
from sklearn.metrics.pairwise import cosine_similarity
import os
from pathlib import Path
import fasttext
import fasttext.util
import sys
sys.path.append("/home/ljj/fastText")
# import tempfile
# from datasets import load_dataset
# import nltk
# from functools import partial
# import multiprocessing
from scipy.linalg import orthogonal_procrustes
from gensim.models import Word2Vec
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
__version__ = "0.0.4"

# CACHE_DIR = (
#     (Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "wechsel").expanduser().resolve()
# )
CACHE_DIR = Path("/home/ljj/model/bin").resolve()
# / "wechsel"：这一部分将目录路径与 "wechsel" 字符串连接，以在缓存目录下创建一个名为 "wechsel" 的子目录。
# .expanduser()：这个方法会将波浪号 ~ 展开为用户的家目录，以确保路径是绝对的。

# .resolve()：这个方法会将路径解析为其规范化的形式，以确保路径不存在符号链接等。

def softmax(x, axis=-1):
    return np.exp(x) / np.sum(np.exp(x), axis=axis, keepdims=True)


class WordEmbedding:

    """
    提供了一种一致的方法来与这些模型交互，而不管使用哪种模型。
    该类包括各种常见操作的方法，并且可以正确检查模型的类型，以确定它是 FastText 还是 Word2Vec 模型。
    Uniform interface to fastText models and gensim Word2Vec models.
    """

    def __init__(self, model):
        self.model = model

        if isinstance(model, fasttext.FastText._FastText):
            self.kind = "fasttext"
        elif isinstance(model, Word2Vec):
            self.kind = "word2vec"
        else:
            raise ValueError(
                f"{model} seems to be neither a fastText nor Word2Vec model."
            ) # 如果不属于两者模型就报错

    def has_subword_info(self):
        # 此方法检查模型是否具有子词信息。
        # 如果它是 FastText 模型，则返回 True，否则返回 False。
        return self.kind == "fasttext"

    def get_words_and_freqs(self):
        #此方法从模型中检索单词及其频率。
        # 对于 FastText 模型，它使用 get_words 并设置 include_freq=True 选项，
        # 而对于 Word2Vec 模型，它提取单词及其计数。
        if self.kind == "fasttext":
            return self.model.get_words(include_freq=True, on_unicode_error="ignore")
        elif self.kind == "word2vec":
            return (self.model.wv.index_to_key, self.model.wv.expandos["count"])

    def get_dimension(self):
        # 此方法返回单词向量的维度。对于 FastText，它使用 get_dimension，
        # 对于 Word2Vec，它检索向量大小。
        if self.kind == "fasttext":
            return self.model.get_dimension()
        elif self.kind == "word2vec":
            return self.model.wv.vector_size

    def get_word_vector(self, word):
        # 给定一个单词，此方法返回其向量表示。对于 FastText，它使用 get_word_vector，
        # 对于 Word2Vec，它使用 model.wv[word]。
        if self.kind == "fasttext":
            return self.model.get_word_vector(word)
        elif self.kind == "word2vec":
            return self.model.wv[word]

    def get_word_id(self, word):
        # 此方法检索单词的 ID。对于 FastText，它使用 get_word_id，
        # 对于 Word2Vec，它检查单词在词汇表中的索引，并在未找到单词时返回 -1。
        if self.kind == "fasttext":
            return self.model.get_word_id(word)
        elif self.kind == "word2vec":
            return self.model.wv.key_to_index.get(word, -1)


def get_subword_embeddings_in_word_embedding_space(
    subwords,counter,subword_idxs, tokenizer, model, max_n_word_vectors=None, use_subword_info=True, verbose=True
):
    # 获取子词信息并将其映射到单词嵌入空间中。
    """
    tokenizer：分词器对象，用于将文本拆分成标记或单词。---我的xlm-roberta
    model：单词嵌入模型，可以是 FastText 或 Gensim Word2Vec 模型。
    max_n_word_vectors：一个可选参数，用于指定要处理的最大单词数量。如果不指定，默认为 None，表示处理所有单词。
    use_subword_info：一个可选布尔值参数，指示是否要使用子词信息。如果为 True，则将使用子词信息，否则将不使用。
    verbose：一个可选布尔值参数，用于控制是否输出详细信息。如果为 True，则输出详细信息；如果为 False，则不输出详细信息。
    """
    # # 假设 subword_idxs 是你想要获取的子词索引列表
    # selected_subword_idxs = [subword_idx for subword_idx in subword_idxs if subword_idx < len(tokenizer)]

    # # 获取符合条件的子词的数量
    # selected_subwords_length = len(selected_subword_idxs)  # 或者 len(selected_subwords)

    one_batch_id_num = subword_idxs.numel()  # 总共一个批次的id个数，包括填充
    # print(num_elements)    # 1980
    # 遍历二维张量的每个元素
    b = subword_idxs.reshape(-1)
    one_batch_id = b.tolist()
    # print(b.size())  # 1980
    # print(type(b))   # <class 'torch.Tensor'>
    # for i in one_batch_id:
    #     token = tokenizer.decode(i).strip() 
        # print(token)

    words, freqs = model.get_words_and_freqs()  # 模型中获取所有单词和频率

    if max_n_word_vectors is None:
        max_n_word_vectors = len(words) # 不指定就取最长，所有单词向量2000000

    sources = {} # 创建一个空字典 sources，用于存储每个标记的单词来源信息
    '''【修改成每一个子词，1254（包括填充）个】'''
    embs_matrix = np.zeros((one_batch_id_num, model.get_dimension())) # 初始化全0矩阵 (ch,300)  (vi,300)

    if use_subword_info:
        if not model.has_subword_info():
            raise ValueError("Can not use subword info of model without subword info!")

        for id, i in zip(one_batch_id, range(one_batch_id_num)):

            """如果你有一句话 "Hello, world!"，分词器可能会生成以下标记序列：["Hello", ",", "world", "!"]，其中标记的数量是4"""
            
            token = tokenizer.decode(id).strip()  # 分词器解码标记序列
            embs_matrix[i] = model.get_word_vector(token)  #1980*300
   
    else:   # 如果不使用子词信息
        embs = {}
        v = []
        # 假设 tokenizer.get_vocab() 返回一个包含单词及其ID的词汇表
        vocab = tokenizer.get_vocab()

        for i in one_batch_id:
            token = tokenizer.decode(i).strip()
            if token not in vocab and token!= '':
                token = '<unk>'  
            if token == '':
                token = '▁'      
            v.append(vocab[token])
        # 创建一个字典 embs，用于存储每个标记对应的单词索引。

        #为特殊符号添加一个索引
        special_tokens = tokenizer.special_tokens_map.values()
        for spi in special_tokens:
            v.append(vocab[spi]) #1987 include special tokens
            
        embs = {value: [] for value in v} # 448每个不同标记对应一个索引列表
        max_n_word_vectors = len(v)  # 对每一个批次和特殊标记进行处理
        for i, word in tqdm(       
            # 使用 tqdm 来迭代单词列表中的前 max_n_word_vectors 个单词
            enumerate(words[:max_n_word_vectors]),
            total=max_n_word_vectors,
            disable=not verbose,
        ):
            for tokenized in [
                # 对每个单词进行分词，分别获取两种不同的分词结果：原始单词和在前面添加一个空格后的单词。
                tokenizer.encode(word, add_special_tokens=False),
                tokenizer.encode(" " + word, add_special_tokens=False),
            ]:
                for token_id in set(tokenized):
                    # 对每个单词添加id索引
                    if token_id not in embs:
                        continue
                    embs[token_id].append(i)
        for i in range(len(embs_matrix)):
            """
            embs_matrix 是一个二维 NumPy 数组，其中每一行代表一个标记（token）或单词，而每一列代表单词嵌入的维度。
            因此，len(embs_matrix) 返回的是标记序列的长度，用于确定数组的行数，以便将子词信息映射到单词嵌入空间中的相应行。
            比如: 00001
                  22202
            """
            if i not in embs:
                continue
            else:
                if len(embs[i]) == 0 : # 当前行长度=0，没有单词映射则跳过
                    continue
            

            weight = np.array([freqs[idx] for idx in embs[i]]) # 计算权重，使用单词频率作为权重
            weight = weight / weight.sum()  # 获得小数表示，降低权重

            vectors = [model.get_word_vector(words[idx]) for idx in embs[i]] # 获取每个关联单词的单词嵌入向量。

            sources[tokenizer.convert_ids_to_tokens([i])[0]] = embs[i]  # 存储每个标记对应哪一个单词即：embs表示
            embs_matrix[i] = (np.stack(vectors) * weight[:, np.newaxis]).sum(axis=0)
            # weight[:, np.newaxis]：将权重数组 weight 转换为一个列向量，以便进行逐元素的乘法操作。
            # 执行逐元素的乘法，将每个单词嵌入向量乘以相应的权重。这将产生一个与 vectors 具有相同形状的 NumPy 数组，其中每个单词嵌入向量都乘以权重。
            # 对上述乘法结果进行求和，沿着轴 0（按行）求和。这将产生一个包含单词嵌入向量的行向量，其中每个维度的值是相应维度上的嵌入向量乘以权重后的总和
            """
            embs_matrix[i] 被赋值为上述求和结果，即将子词信息映射到单词嵌入空间中的行向量。每一行是一个子词信息
            这行代码的目的是计算每个标记（token）的单词嵌入向量，其中每个维度的值是考虑权重后的总和。
            """
    return embs_matrix, sources


# def train_embeddings(
#     text_path: str,
#     language=None,
#     tokenize_fn=None,
#     encoding=None,
#     epochs=20,
#     **kwargs,
# ):
#     """
#     这个函数是用来训练 fastText 嵌入模型的实用工具函数
#     Utility function to train fastText embeddings.

#     Args:
#         text_path: 要用于训练的明文文件的路径.
#         language: 用于 Punkt 分词器的语言设置。Punkt 是 NLTK 库中的一个句子分割工具。
#         tokenize_fn: 一个可选的用于分词文本的自定义函数。如果不提供此函数，则会使用 Punkt 分词器。
#         encoding: 文件编码方式
#         epochs: 训练模型的（epochs）数。
#         kwargs: 额外的参数，将传递给 fasttext.train_unsupervised 函数

#     Returns:
#         训练一个 fastText 模型并返回该模型，以便后续的文本处理和嵌入表示.
#     """
#     if tokenize_fn is None:
#         if language is None:
#             raise ValueError(
#                 "`language` must not be `None` if no `tokenize_fn` is passed!"
#             )
      
#         # 对文本进行分词。如果没有提供 tokenize_fn，则使用 NLTK 的 Punkt 分词器。
#         tokenize_fn = partial(nltk.word_tokenize, language=language)


#     """
#     【修改此处，下载数据从本地读取】

#     """

#     if os.path.isfile(text_path):
#         with open(text_path, "r", encoding="utf-8") as file:
#             data = []
#             for line in file:
#                 line = line.strip().split('\n')
#                 data.append([line] + ["\n"])
        
#         # 现在，你可以使用 data 初始化 dataset 变量，根据你的需要进行进一步处理。
#         dataset = data
#     else:
#         print(f"File '{text_path}' not found.")

#     # if text_path.endswith(".txt"):
#     #     dataset = load_dataset("text", data_files=text_path, split="train")
#     # if text_path.endswith(".json") or text_path.endswith(".jsonl"):
#     #     dataset = load_dataset("json", data_files=text_path, split="train")

#     dataset = dataset.map(
#         # 对加载的数据集进行映射操作，使用 Python 的 multiprocessing 库来并行处理。
#         # 在这个映射操作中，对数据集的每一行进行处理，将文本字段（"text"）中的文本内容分词，然后用空格连接起来，以便后续处理。
#         lambda row: {"text": " ".join(tokenize_fn(row["text"]))},
#         num_proc=multiprocessing.cpu_count(),
#     )

    
#     # 指定临时文件生成的目录
#     out_file = tempfile.NamedTemporaryFile("w+", dir="/home/ljj/model")
#     # 创建一个临时文件 out_file，用于存储处理后的文本数据。这个文件将被用于 fastText 模型的训练。

#     for text in dataset["text"]:
#         # 将text写入临时文件中
#         out_file.write(text + "\n")

#     return fasttext.train_unsupervised(
#         out_file.name, # 保存处理后文本数据的文件路径
#         dim=100,
#         neg=10, # 负采样数量设置为 10
#         model="cbow", # 使用 Continuous Bag of Words (CBOW) 模型。
#         minn=5,
#         maxn=5, # 控制子词的最小和最大长度
#         epoch=epochs,
#         **kwargs,
#     )

  

def load_embeddings(identifier: str, verbose=True):
    """
    Utility function to download and cache embeddings from https://fasttext.cc.

    Args:
        identifier: 2-letter language code.
        这是一个2个字母的语言代码，以及verbose输出详细信息，这是一个布尔标志，默认为True。

    Returns:
        fastText model loaded from https://fasttext.cc/docs/en/crawl-vectors.html.
    """
    if os.path.exists(identifier):
        path = Path(identifier)
    else:
        logging.info(
            f"Identifier '{identifier}' does not seem to be a path (file does not exist). Interpreting as language code."
        )

        path = CACHE_DIR / f"cc.{identifier}.300.bin"

        # 如果路径不存在则会从网络下载并且解压---自己下载好放在那边
        # if not path.exists():
        #     path = download(
        #         f"https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{identifier}.300.bin.gz",
        #         CACHE_DIR / f"cc.{identifier}.300.bin.gz",
        #         verbose=verbose,
        #     )
        #     path = gunzip(path)

    return fasttext.load_model(str(path))  # 返回模型


def create_target_embeddings(
    get_vocab,
    source_subwords,
    targetr_subwords,
    source_counter,
    target_counter,
    source_subword_idxs,
    target_subword_idxs,
    source_subword_embeddings,
    target_subword_embeddings,
    source_tokenizer,
    target_tokenizer,
    source_matrix,
    neighbors=10,
    temperature=0.1,
    verbose=True,
):
    
    # target_subword_embeddings = torch.tensor(target_subword_embeddings).to(device)
    # source_subword_embeddings = torch.tensor(source_subword_embeddings).to(device)
    # source_matrix = torch.tensor(source_matrix).to(device)
    def get_n_closest(token_id, similarities, top_k):
        # 用于查找与给定的目标词语最相似的源语言词嵌入。---对齐第一步
        if (target_subword_embeddings[token_id] == 0).all():
            # 如果目标词语没有对应的源语言词嵌入（全零向量），则返回 None。
            return None
        
        # 找最相似的前Top个索引，以及对于的token这里是与目标词语相似度最高的 top_k 个源语言词语
        best_indices = np.argpartition(similarities, -top_k)[-top_k:]
        best_tokens = source_tokenizer.convert_ids_to_tokens(best_indices)
        # 并返回相似度权重-best。
        # 对一组令牌-相似性得分对进行排序，根据它们的相似性分数进行降序排序。
        best = sorted(
            [
                (token, similarities[idx])
                for token, idx in zip(best_tokens, best_indices)
            ],
            key=lambda x: -x[1],
        )

        return best
    
    s_one_batch_id_num = source_subword_idxs.numel()  # 总共一个批次的id个数，包括填充
    # print(num_elements)    # 1980
    # 遍历二维张量的每个元素
    s = source_subword_idxs.reshape(-1)
    s_one_batch_id = s.tolist()
    t = target_subword_idxs.reshape(-1)
    t_one_batch_id = t.tolist()
    # source_vocab = source_tokenizer.get_vocab()
    source_vocab = get_vocab
    target_vocab = get_vocab

    # 创建一个与 source_matrix 具有相同列数，但行数与 target_tokenizer 的长度相同的零矩阵
    #source_matrix (55,36,768)
               
    target_matrix = np.zeros(
        (target_subword_idxs.numel(), source_matrix.shape[1]), dtype=source_matrix.dtype   # 1254*768 ->便于转化成57,22,768
    )
    # print(target_matrix.shape,type(target_matrix))  #(1254, 768)  
    # 计算 source_matrix 的均值和标准差
    mean, std = (
        source_matrix.mean(0),
        source_matrix.std(0),
    )
    # 创建一个随机矩阵，其值服从正态分布，使用随机种子（RandomState）以确保可重复性
    random_fallback_matrix = np.random.RandomState(1234).normal(
        mean, std, target_matrix.shape # 1254*768
    )
   
    # 定义批处理大小
    batch_size = len(target_matrix)   # 1254一次全部

    n_matched = 0
    
    not_found = []
     
    sources = {}
      
    for i in tqdm(
        range(int(math.ceil(len(target_matrix) / batch_size))), disable=not verbose
        
    ):
        start, end = (
            i * batch_size,# 当前批次的起始索引
            min((i + 1) * batch_size, len(target_matrix)),# 当前批次的结束索引，不超过目标矩阵的长度
        )
        # print(start, end) # 0 1254
        # 计算相似性矩阵 （1980,）
        similarities = cosine_similarity( 
            target_subword_embeddings[start:end], 
            source_subword_embeddings
        ) 
        for token_id in range(start, end):
             # 调用 get_n_closest 函数，获取与当前tokan最相似的n个tokens
            closest = get_n_closest(token_id, similarities[token_id - start], neighbors)
            s = similarities[token_id - start]
            #print(s)

            if closest is not None:
                tokens, sims = zip(*closest)
                weights = softmax(np.array(sims) / temperature, 0)
                # 存储相邻源 tokens 以及相似性
                
                sources[target_tokenizer.convert_ids_to_tokens(token_id)] = (
                    tokens,
                    weights,
                    sims,
                )
                source_token = target_tokenizer.convert_ids_to_tokens(token_id)
                # print("原始越南语词：", source_token)
                # print("十个最相似的中文的词", tokens)
                simsshape = np.shape(sims)
                # print("sims shape:", simsshape)  #(10,)
                # print("十个最相似的中文的词的相似度:", sims)
                
                emb = np.zeros(target_matrix.shape[1]) 

                for i, close_token in enumerate(tokens):
                    # 将源语言中的嵌入向量乘以相应的权重，并将结果添加到 emb 中。
                    """【# 源语言的向量嵌入 ×相似度权重】"""
                    emb += source_matrix[source_vocab[close_token]] * weights[i]  # 源语言的向量嵌入 ×相似度权重

                target_matrix[token_id] = emb # emb [768,]; target_matrix [1254,768]

                n_matched += 1
            else:
                # 如果没有找到匹配的标记，将使用备用随机嵌入
                target_matrix[token_id] = random_fallback_matrix[token_id]
                not_found.append(target_tokenizer.convert_ids_to_tokens([token_id])[0])
    special_tokens_map_values = source_tokenizer.special_tokens_map.values()
    for token in special_tokens_map_values:
        # 首先检查特殊标记是否是字符串，因为特殊标记可以是字符串或字符串列表。
        # 对于字符串标记，将其转化为一个包含该字符串的单元素列表，以便进行后续处理。
        if isinstance(token, str):
            token = [token]
        # 对于每个特殊标记 t，代码检查该标记是否存在于目标语言分词器的词汇表（vocab）中。
        for t in token:
            if t in target_vocab and t != "<mask>":
                # 代码将源语言嵌入矩阵中的相应位置的嵌入向量赋值给目标语言嵌入矩阵中的相应位置。
                """因为<mask>的id是250001超过下标索引，舍去 其余是
                    <s>:    0
                    </s>:   2
                    <unk>:  3
                    </s>:   2
                    <pad>:  1
                    <s>:    0"""
                target_matrix[target_vocab[t]] = source_matrix[
                    source_vocab[t]
                ]
                # print(f"{target_tokenizer.get_vocab()[t]}\t{source_tokenizer.get_vocab()[t]}")

    logging.info(
        f"Matching token found for {n_matched} of {len(target_matrix)} tokens."
    )
    print(f"Matching token found for {n_matched} of {len(target_matrix)} tokens.")
    # 将匹配的嵌入向量从源语言嵌入矩阵复制到目标语言嵌入矩阵中。

    # target_matrix=1254*768 -> 750*768
    """---将第二维度的22子词合并成10个词的嵌入表示：1 用词的第一个子词，2 用最后一个子词， 3 用头尾子词的均值---"""
    # 先根据id判断是否是同一个词的子词，找出对应的词嵌入表示,每一个组合存在一个list中
                
    """------"""
    
    return target_matrix, not_found, sources  # target_matrix=1254*768


@dataclass
class WECHSELInfo:
    source_subword_sources: Dict
    target_subword_sources: Dict
    sources: Dict
    not_found: Dict


# WECHSEL
class WECHSEL:
    def _compute_align_matrix_from_dictionary(
        self, source_embeddings, target_embeddings, dictionary
    ):
        """方法的主要任务是在这个双语词典中查找对应的单词，
        然后使用这些对应的单词来计算嵌入对齐矩阵。"""
        # source_embeddings, target_embeddings源语言和目标语言的嵌入模型
        correspondences = [] # 用于存储对应关系的源语言和目标语言单词的嵌入矢量对

        for source_word, target_word in dictionary:
            for trg_w in (source_word, source_word.lower(), source_word.title()):
                for src_w in (target_word, target_word.lower(), target_word.title()):
                    src_id = source_embeddings.get_word_id(src_w)
                    trg_id = target_embeddings.get_word_id(trg_w)
                    # src_id2 = source_embeddings.get_word_id(trg_w)
                    # trg_id2 = target_embeddings.get_word_id(src_w)
                    # 增加对应的机会，因为有时候不同形式的单词可能具有相同的嵌入。也属于一个单词

                    if src_id != -1 and trg_id != -1: # 在嵌入模型中能找到
                        # print(f"{src_w}\t{trg_w}")
                        # print(f"{source_embeddings.get_word_vector(src_w)}\t{target_embeddings.get_word_vector(trg_w)}")
                        correspondences.append(
                            [   # 嵌入矢量对的添加
                                source_embeddings.get_word_vector(src_w),
                                target_embeddings.get_word_vector(trg_w),
                            ]
                        )
                    # if src_id2 != -1 and trg_id2 != -1: # 在嵌入模型中能找到
                    #     correspondences.append(
                    #         [   # 嵌入矢量对的添加
                    #             source_embeddings.get_word_vector(trg_w),
                    #             target_embeddings.get_word_vector(src_w),
                    #         ]
                    #     )
        correspondences = np.array(correspondences) # shape = (171489, 2, 300) size = 104742*2*300

        align_matrix, _ = orthogonal_procrustes(
            # 计算对齐举证
            correspondences[:, 0], correspondences[:, 1] # 分别表示提取所有行的第 0 列和第 1 列
        )      # align_matrix  300*300

        """
        总的来说，这段代码的功能是基于双语词典中的对应关系来计算源语言和目标语言嵌入之间的线性映射，以实现嵌入的对齐。
        这是一个常见的迁移学习技术，用于处理多语言自然语言处理任务
        """
        print(f"align_matrix has got, its shape is {align_matrix.shape}")
        return align_matrix

    def __init__(
        self,
        source_embeddings,
        target_embeddings,
        align_strategy,
        bilingual_dictionary,  
    ):
        """
        Args:
            source_embeddings: fastText model or gensim Word2Vec model in the source language.

            target_embeddings: fastText model or gensim Word2Vec model in the source language.
            align_strategy: either of "bilingual_dictionary" or `None`.
                - If `None`, embeddings are treated as already aligned.
                - If "bilingual dictionary", a bilingual dictionary must be passed
                    which will be used to align the embeddings using the Orthogonal Procrustes method.
            bilingual_dictionary: path to a bilingual dictionary. The dictionary must be of the form
                ```
                english_word1 \t target_word1\n
                english_word2 \t target_word2\n
                ...
                english_wordn \t target_wordn\n
                ```
                alternatively, pass only the language name, e.g. "german", to use a bilingual dictionary
                stored as part of WECHSEL (https://github.com/CPJKU/wechsel/tree/main/dicts).

        """
        print("------Wechsel initialization is running------")
        source_embeddings = WordEmbedding(source_embeddings)
        target_embeddings = WordEmbedding(target_embeddings)

        min_dim = min(
            #这一行计算source_embeddings和target_embeddings的维度（dimension），并将其中较小的维度赋给min_dim变量。
            source_embeddings.get_dimension(), target_embeddings.get_dimension()
        )  # min_dim=300
        if source_embeddings.get_dimension() != min_dim:
            # 这一行检查source_embeddings的维度是否等于min_dim，如果不相等，则执行下一行的代码。
            fasttext.util.reduce_model(source_embeddings.model, min_dim)
            # 这一行使用fasttext.util.reduce_model函数将source_embeddings模型的维度减小到min_dim。
        if target_embeddings.get_dimension() != min_dim:
            fasttext.util.reduce_model(source_embeddings.model, min_dim)
        print(f"source and target dimension's min_dim={min_dim}")

        if align_strategy == "bilingual_dictionary":
            if bilingual_dictionary is None:
                # 设置为none会报错
                raise ValueError(
                    "`bilingual_dictionary` must not be `None` if `align_strategy` is 'bilingual_dictionary'."
                )

            # if not os.path.exists(bilingual_dictionary):
            #     # 双鱼字典路劲不存在会自己下载
            #     bilingual_dictionary = download(
            #         f"https://raw.githubusercontent.com/CPJKU/wechsel/main/dicts/data/{bilingual_dictionary}.txt",
            #         CACHE_DIR / f"{bilingual_dictionary}.txt",
            #     )

            dictionary = []
            # 遍历字典
            for line in open(bilingual_dictionary):
                line = line.strip()
                try:
                    source_word, target_word = line.split("\t")
                except ValueError:
                    source_word, target_word = line.split()
                # 将源语言词和目标语言词的对存储为元组，然后将该元组添加到dictionary列表中
                dictionary.append((source_word, target_word))

            align_matrix = self._compute_align_matrix_from_dictionary(
                # 根据字典信息得到计算后返回的对其举证
                source_embeddings, target_embeddings, dictionary
            ) 
            # lambda函数，用于将输入矩阵（matrix）与之前计算的align_matrix相乘，实现源语言嵌入的变换。
            # 这是在使用"bilingual_dictionary"对齐策略时的源语言嵌入变换操作
            self.source_transform = lambda matrix: matrix @ align_matrix
            # x返回自身，即不进行任何变换--因为源语言嵌入已经被对齐，所以目标语言嵌入不需要变换。
            self.target_transform = lambda x: x
            
        elif align_strategy is None:
            # 这一行检查align_strategy是否等于None，如果是，执行下一行的代码块。这表示使用None作为对齐策略，
            # 意味着嵌入已经被认为是对齐的。---就不进行操作了
            self.source_transform = lambda x: x
            self.target_transform = lambda x: x
        else:
            raise ValueError(f"Unknown align strategy: {align_strategy}.")
        # 最后，这一行将处理后的source_embeddings赋给类的成员变量source_embeddings，以便之后可以在类的其他方法中使用。
        self.source_embeddings = source_embeddings
        self.target_embeddings = target_embeddings
        print("------Wechsel initialization is complete!------")

    def apply(
        self,
        get_vocab,
        source_subwords,
        targetr_subwords,
        source_counter,
        target_counter,
        source_subword_idxs,
        target_subword_idxs,
        source_tokenizer,
        target_tokenizer,
        source_matrix,          #源语言的嵌入举证
        use_subword_info=True,
        max_n_word_vectors=None,
        neighbors=10,
        temperature=0.1,
    ):
         
        """
        Applies WECHSEL to initialize an embedding matrix.
        用于将WECHSEL应用于源语言和目标语言的嵌入，以创建目标语言的嵌入矩阵。
        它执行子词嵌入的获取、对齐、归一化等操作，最终生成目标嵌入矩阵和相关的信息。

        Args:
            source_tokenizer: T^s, the tokenizer in the source language.
            target_tokenizer: T^t, the tokenizer in the target language.
            source_matrix: E^s, the embeddings in the source language.
            use_subword_info: Whether to use fastText subword information. Default true.
            max_n_word_vectors: Maximum number of vectors to consider (only relevant if `use_subword_info` is False).

        Returns:
            target_matrix: The embedding matrix for the target tokenizer.
            info: Additional info about word sources, etc.
        """
        (
            source_subword_embeddings,  # 其实是一个emb的矩阵 (1980,300)
            source_subword_sources,
        ) = get_subword_embeddings_in_word_embedding_space(
            source_subwords,
            source_counter,
            source_subword_idxs,
            source_tokenizer,
            self.source_embeddings,
            use_subword_info=use_subword_info,
            max_n_word_vectors=max_n_word_vectors,
        )
        (
            target_subword_embeddings,   #(1254,300)
            target_subword_sources,
        ) = get_subword_embeddings_in_word_embedding_space(
            targetr_subwords,
            target_counter,
            target_subword_idxs,
            target_tokenizer,
            self.target_embeddings,
            use_subword_info=use_subword_info,
            max_n_word_vectors=max_n_word_vectors,
        )
        soriginal_embeddings = source_subword_embeddings
        toriginal_embeddings = target_subword_embeddings

        # align  使用之前的函数初步进行空间映射对齐操作
        source_subword_embeddings = self.source_transform(source_subword_embeddings)  # (1980,300)*(300,300)
        # 判断source_subword_embeddings经过self.source_transform变化后是否和原来的不同
        # if np.allclose(soriginal_embeddings, source_subword_embeddings):
        #     print("source_subword_embeddings经过self.source_transform变化后与原始的相同。")
        # else:
        #     print("source_subword_embeddings经过self.source_transform变化后与原始的不同。")
        target_subword_embeddings = self.target_transform(target_subword_embeddings)
        # if np.allclose(toriginal_embeddings, target_subword_embeddings):
        #     print("target_subword_embeddings经过self.target_transform变化后与原始的相同。")
        # else:
        #     print("target_subword_embeddings经过self.target_transform变化后与原始的不同。")
       
       # L2 Constraint ---> 归一化的作用
        source_subword_embeddings /= (
            np.linalg.norm(source_subword_embeddings, axis=1)[:, np.newaxis] + 1e-8
        )
        target_subword_embeddings /= (
            np.linalg.norm(target_subword_embeddings, axis=1)[:, np.newaxis] + 1e-8
        )
        # 创建目标嵌入矩阵。它还返回未找到的词条、来源等附加信息。
        target_matrix, not_found, sources = create_target_embeddings(
            get_vocab,
            source_subwords,  # len()=1980 tuple
            targetr_subwords, # len()=1254 tuple
            source_counter,
            target_counter,   
            source_subword_idxs, # [55,36] tenosr
            target_subword_idxs,  # [57,22] tensor
            source_subword_embeddings, # (1980,300) array
            target_subword_embeddings, # (1254,300) array
            source_tokenizer,
            target_tokenizer,
            source_matrix.copy(),  #(1980,768) array
            neighbors=neighbors,   # 10
            temperature=temperature,  # 0.1
        )
        
        # 返回target_embeddings, info
        return target_matrix, WECHSELInfo(
            source_subword_sources=source_subword_sources,
            target_subword_sources=target_subword_sources,
            sources=sources,
            not_found=not_found,
        )
