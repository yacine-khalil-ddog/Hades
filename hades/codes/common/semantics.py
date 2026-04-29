'''
Be aware that a log sequence inside a chunk has been padded.
'''
import re
import pickle
def tokenize(log):
    word_lst_tmp = re.findall(r"[a-zA-Z]+", log)
    word_lst = []
    for word in word_lst_tmp:
        res = list(filter(None, re.split("([A-Z][a-z][^A-Z]*)", word)))
        if len(res) == 0: word_lst.append(word.lower())
        else: word_lst.extend([w.lower() for w in res])
    return word_lst

from gensim.models import Word2Vec, FastText
from gensim.models import KeyedVectors
import os
class Vocab:
    def __init__(self, **kwargs):
        self.embedding_dim = kwargs["word_embedding_dim"]
        self.save_dir = kwargs["word2vec_save_dir"]
        self.model_type = kwargs["word2vec_model_type"]
        self.epochs = kwargs["word2vec_epoch"]
        self.word_window = kwargs["word_window"]
        self.log_lenth = 0
        self.save_path = os.path.join(self.save_dir, self.model_type+"-"+str(self.embedding_dim)+".model")

    def get_word2vec(self, logs):
        if os.path.exists(self.save_path): #load
            if self.model_type == "naive" or self.model_type == "skip-gram": 
                model = Word2Vec.load(self.save_path)
            elif self.model_type == "fasttext": 
                model = FastText.load(self.save_path)
        else:
            ####### Load log corpus #######
            sentences = [["padding"]]
            for log in logs:
                word_lst = tokenize(log)
                if len(set(word_lst)) == 1 and word_lst[0] == "padding": continue
                self.log_lenth = max(self.log_lenth, len(word_lst))
                sentences.append(word_lst)
            
            ####### Build model #######
            if self.model_type == "naive": 
                model = Word2Vec(window=self.word_window, min_count=1, vector_size=self.embedding_dim)
            elif self.model_type == "skip-gram": 
                model = Word2Vec(sg=1, window=self.word_window, min_count=1, vector_size=self.embedding_dim)
            elif self.model_type == "fasttext": 
                model = FastText(window=self.word_window, min_count=1, vector_size=self.embedding_dim)
            model.build_vocab(sentences)
            
            ####### Train and Save#######
            model.train(sentences, total_examples=len(sentences), epochs=self.epochs)
            os.makedirs(self.save_dir, exist_ok=True)
            model.save(self.save_path)

        self.word2vec = model
        self.wv = model.wv; del model.wv

from sklearn.base import BaseEstimator   
import numpy as np
import logging    
import itertools

class FeatureExtractor(BaseEstimator):
    def __init__(self, **kwargs):
        self.feature_type = kwargs["feature_type"]
        self.data_type = kwargs["data_type"]
        self.log_window_size = kwargs["log_window_size"]
        self.model_type = kwargs["word2vec_model_type"]
        self.embedding_dim = kwargs["word_embedding_dim"]
        self.vocab = Vocab(**kwargs)
        self.meta_data = {"num_labels":2, "max_log_lenth":1}
        self.oov = set()
    

    def __log2vec(self, log): 
        word_lst = tokenize(log)
        feature = []
        for word in word_lst:
            if word in self.known_words:
                feature.append(self.word_vectors[word])
            else:
                self.oov.add(word)
                if self.model_type == "naive" or self.model_type == "skip-gram": 
                    feature.append(np.random.rand(*self.word_vectors["padding"].shape)-0.5) #[-0.5, 0.5]
                else: 
                    feature.append(self.word_vectors[word])
        return np.array(feature).mean(axis=0).astype("float32") #[embedding_dim]
        
    def __seqs2feat(self, seqs): #seqs in a chunk, with the number of chunk_length
        if self.feature_type == "word2vec":
            return np.array([[self.__log2vec(log) for log in seq] for seq in seqs]).astype("float32")
        if self.feature_type == "sequential":
            return np.array([self.log2id_train.get(log, 1) for log in seqs]).astype("float32")
    

    def fit(self, chunks):
        total_logs = list(itertools.chain(*[v["logs"] for _, v in chunks.items()]))
        self.ulog_train = set(total_logs)
        self.id2log_train = {0: "oovlog"}
        self.id2log_train.update({idx: log for idx, log in enumerate(self.ulog_train, 1)})
        self.log2id_train = {v: k for k, v in self.id2log_train.items()}
        logging.info("{} tempaltes are found.".format(len(self.log2id_train)-1))
        
        if self.feature_type == "word2vec":
            self.vocab.get_word2vec(total_logs)
            self.word_vectors = self.vocab.wv
            self.known_words = self.vocab.wv.key_to_index #known word list
            self.meta_data["vocab_size"] = len(self.known_words)
            self.meta_data["max_log_lenth"] = self.vocab.log_lenth if self.vocab.log_lenth>0 else 50
        
        elif self.feature_type == "sequentials":
            self.meta_data["vocab_size"] = len(self.log2id_train)
        
        else: raise ValueError("Unrecognized feature type {}".format(self.feature_type))

    def transform(self, chunks, datatype="train"):
        logging.info("Transforming {} data.".format(datatype))
        
        if not ("train" in datatype): # handle new logs
            total_logs = list(itertools.chain(*[v["logs"] for _, v in chunks.items()]))
            ulog_new = set(total_logs) - self.ulog_train
            logging.info(f"{len(ulog_new)} new templates show.")
            for u in ulog_new: print(u)
        
        for id, item in chunks.items():
            chunks[id]["log_features"] = self.__seqs2feat(item["seqs"])
            
        if len(self.oov) > 0:
            logging.info("{} OOV words: {}".format(len(self.oov), ",".join(list(self.oov))))

        return chunks


class RawLogEmbedder:
    """Drop-in replacement for FeatureExtractor that bypasses Drain parsing
    and Word2Vec-on-templates, embedding each log line directly via a
    sentence transformer. Same external interface: fit(chunks),
    transform(chunks, datatype) -> writes chunks[id]['log_features']
    of shape [L, S, E].

    Notes:
      - The pickle's chunks[*]['seqs'] field is read line-by-line. If those
        entries are still Drain templates (parsed-log preprocess output),
        this isolates the embedder change only. To truly test 'raw vs
        parsed', regenerate the pickles with raw log content in seqs/logs
        (see hades/preprocess/get_chunks_raw.py).
      - Set --word_embedding_dim to match the chosen model (384 for
        all-MiniLM-L6-v2, 768 for all-mpnet-base-v2). A dim mismatch is
        logged and self.embedding_dim is rewritten, but downstream layers
        already consumed the flag, so prefer to fix the flag.
      - Cached on disk; second run is fast.
      - Requires `pip install sentence-transformers`.
    """

    def __init__(self, **kwargs):
        self.feature_type = kwargs["feature_type"]
        self.log_window_size = kwargs["log_window_size"]
        self.embedding_dim = kwargs["word_embedding_dim"]
        self.model_name = kwargs.get(
            "raw_model_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.batch_size = kwargs.get("raw_embed_batch", 256)
        self.cache_dir = kwargs.get("raw_cache_dir", "../trained_wv/raw_cache/")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.meta_data = {"num_labels": 2, "vocab_size": 1, "max_log_lenth": 1}
        self.model = None
        self._cache = {}
        self._cache_loaded = False

    def _ensure_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            logging.info("Loading sentence transformer: {}".format(self.model_name))
            self.model = SentenceTransformer(self.model_name)
            actual = self.model.get_sentence_embedding_dimension()
            if actual != self.embedding_dim:
                logging.warning(
                    "Sentence transformer dim {} != --word_embedding_dim {}. "
                    "Rerun with --word_embedding_dim {} to match the rest of the model.".format(
                        actual, self.embedding_dim, actual))
                self.embedding_dim = actual

    def _cache_path(self):
        safe = self.model_name.replace("/", "__")
        return os.path.join(self.cache_dir, safe + ".pkl")

    def _load_cache(self):
        if self._cache_loaded:
            return
        p = self._cache_path()
        if os.path.exists(p):
            with open(p, "rb") as fr:
                self._cache = pickle.load(fr)
            logging.info("Loaded {} cached log embeddings from {}".format(len(self._cache), p))
        self._cache_loaded = True

    def _save_cache(self):
        with open(self._cache_path(), "wb") as fw:
            pickle.dump(self._cache, fw)

    def _embed_batch(self, lines):
        self._ensure_model()
        embs = self.model.encode(
            lines, batch_size=self.batch_size,
            show_progress_bar=False, convert_to_numpy=True)
        return embs.astype("float32")

    def fit(self, chunks):
        self._load_cache()
        unique = set()
        for _, v in chunks.items():
            unique.update(v["logs"])
        novel = [l for l in unique if l not in self._cache]
        if novel:
            logging.info("Embedding {} novel log lines".format(len(novel)))
            embs = self._embed_batch(novel)
            for log, emb in zip(novel, embs):
                self._cache[log] = emb
            self._save_cache()
        self.meta_data["vocab_size"] = max(1, len(self._cache))
        self.meta_data["max_log_lenth"] = self.log_window_size

    def _seqs2feat(self, seqs):
        L, S = len(seqs), len(seqs[0])
        out = np.zeros((L, S, self.embedding_dim), dtype="float32")
        missing = list({log for seq in seqs for log in seq if log not in self._cache})
        if missing:
            for log, emb in zip(missing, self._embed_batch(missing)):
                self._cache[log] = emb
        for i, seq in enumerate(seqs):
            for j, log in enumerate(seq):
                out[i, j] = self._cache[log]
        return out

    def transform(self, chunks, datatype="train"):
        self._load_cache()
        logging.info("Transforming {} data with raw-log embedder.".format(datatype))
        pre = len(self._cache)
        for id_, item in chunks.items():
            chunks[id_]["log_features"] = self._seqs2feat(item["seqs"])
        if len(self._cache) > pre:
            logging.info("Cache grew by {} entries; saving.".format(len(self._cache) - pre))
            self._save_cache()
        return chunks
