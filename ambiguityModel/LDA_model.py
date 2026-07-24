
"""
run `python -m ambiguityModel.LDA_model` to execute the LDA model
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
import pkuseg

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from ambiguityModel.models.secret.stop_words import get_stop_words

class LDA_Model:
    def __init__(self, topics: int):

        # corpus
        self.corpus_folder = "data/corpus/"

        # mappers
        self.mapper_folder = "data/keywordMapper/"
        os.makedirs(self.mapper_folder, exist_ok=True)

        # models
        self.N_topic = topics
        self.model_folder = f"ambiguityModel/models/config_{topics}"
        os.makedirs(self.model_folder, exist_ok=True)

        try: 
            self.lda = joblib.load(f"{self.model_folder}/lda_model.pkl")
            self.vectorizer = joblib.load(f"{self.model_folder}/vectorizer.pkl")
        except FileNotFoundError:
            print("❌ LDA model or vectorizer not found. Please train the model first.")
        
        # stopwords and segmenter
        self.chinese_stopwords, self.english_stopwords = get_stop_words()
        self.chinese_segmenter = pkuseg.pkuseg()

        # use a cache to store preprocessed documents to avoid redundant processing
        self.preprocessed_cache = {}

    @staticmethod
    def tokenizer(txt: str):
        return txt.split()


    def load_corpus(self, folder):
        """
        Load all .txt files as the training corpus
        Output:
        - corpus : list[str] = [corpus1, corpus2, ...]
        """

        corpus : list[str] = []

        for sub_folder in os.listdir(folder):

            print(f"🔁 Loading Corpus in from {sub_folder}")

            sub_folder_path = os.path.join(folder, sub_folder)
            try:
                files = sorted([f for f in os.listdir(sub_folder_path) if f.endswith(".txt")])
                if not files:
                    raise ValueError(f"❌ No .txt files found in {sub_folder_path}")

                for fname in files:
                    path = os.path.join(sub_folder_path, fname)
                    with open(path, "r", encoding="utf-8") as f:
                        corpus.append(f.read())

            except Exception as e:
                raise RuntimeError(f"❌ Error loading corpus from {sub_folder_path}: {e}")

        print(f"✅ Totally Loading {len(corpus)} documents as the training corpus.")
        
        return corpus


    def preprocess_text(self, doc):
        """
        Preprocess the text: (Training & Inference)
        - remove punctuation
        - segment Chinese using pkuseg
        - clean English tokens
        - remove stopwords
        - remove meaningless tokens
        """
        # Segment Chinese + English
        tokens = self.chinese_segmenter.cut(doc)

        output = []
        for tok in tokens:
            tok = tok.strip()

            if not tok:
                continue

            # English word
            if re.match(r"[A-Za-z]", tok):
                tok = tok.lower()
                if tok not in self.english_stopwords:
                    output.append(tok)
                continue

            # Chinese word (remove stopwords and 1-char words)
            if tok not in self.chinese_stopwords:
                output.append(tok)

        result = " ".join(output)

        return result


    def build_keyword_cache(self, keyword_list: list[str]):
        """
        Build keyword preprocessing cache to avoid redundant processing during inference.
        - to fix bottleneck
        """
        print("🔁 Building keyword preprocessing cache...")
        for k in keyword_list:
            parsed_str = self.preprocess_text(k)
            self.preprocessed_cache[k] = set(parsed_str.split())

        print(f"✅ Cache built for {len(keyword_list)} keywords.")


    def train_lda_model(self, _exist: bool):
        """
        Train the LDA model using the cleaned corpus.
        
        Variables: 
        - _exist: bool, indicates whether the LDA model already trained and saved. 
        """
        if _exist:
            print("\n ========== LDA Model Already Exists. Skip Training. ========== \n")
            return

        else:

            corpus_cleaned: list[str] = []
            corpus_raw = self.load_corpus(self.corpus_folder)
            corpus_cleaned = [self.preprocess_text(doc) for doc in corpus_raw]

            print("🔁 LDA Model Training")
            vectorizer = CountVectorizer(
                analyzer=self.tokenizer,     
                max_df=0.90,                 # 捨棄出現在超過 90% 文章的字詞
                max_features=50000,          # 限制模型最多只記住出現頻率最高的前 50,000 個詞彙
            )

            X = vectorizer.fit_transform(corpus_cleaned)

            lda = LatentDirichletAllocation(n_components=self.N_topic, random_state=0)
            lda.fit(X)
            joblib.dump(lda, f"{self.model_folder}/lda_model.pkl")
            joblib.dump(vectorizer, f"{self.model_folder}/vectorizer.pkl")

            print("✅ Finish Model Training")


    def test_lda_model(self, input: list[str] | str) -> float:
        """
        Calculate the topic entropy
        - input
            1. string
            2. string list of keyword portfolio
        """

        if isinstance(input, str):
            inf_input = input
        elif isinstance(input, list):
            inf_input = " ".join(input)
        else:
            raise ValueError("❌ Invalid input type. Please provide a string or a list of strings.")

        X = self.vectorizer.transform([inf_input])
        topic_distribution = self.lda.transform(X)
        scores = topic_distribution[0]
        entropy = -np.sum(scores * np.log(scores))

        return entropy


    def build_keyword_mapper(self, keywords: list[str], csv_path: str) -> None:
        """
        Build a keyword mapper that maps each keyword to its length and topic entropy.
        - keyword: str
        - length: int = how many words in the keyword, split by space
        - topic_entropy: float
        """

        df = pd.DataFrame(columns=["keyword", "keyword_length", "topic_entropy"])

        for keyword in keywords:
            length = len(keyword.split())
            inf_input = lda_model.preprocess_text(keyword)
            topic_entropy = self.test_lda_model(inf_input)
            df = pd.concat([df, pd.DataFrame([{"keyword": keyword, "keyword_length": length, "topic_entropy": topic_entropy}])], ignore_index=True)

        df.sort_values(by="topic_entropy", ascending=False, inplace=True)
        df.to_csv(csv_path, encoding="utf-8", index=False)

if __name__ == "__main__":
    lda_model = LDA_Model(topics=20)

    # Case 1: main ambiguity testing
    lda_model.train_lda_model(_exist=True)
    input = "4 gle"
    inf_input = lda_model.preprocess_text(input)
    res = lda_model.test_lda_model(inf_input)
    print(f"Topic Entropy for '{input}': {res}")

    # Case 2: build keyword mapper
    campaign_sets = [("wireless", "3212-Wireless"), ("energy_saving", "3266-ES"), ("ai", "3160-AI")]
    for campaign_type, campaign_code in campaign_sets:

        google_df = pd.read_csv(f"data/clean_keywordPerformance/Cleaned_GA_{campaign_code}.csv")
        keyword_list = google_df["Keyword"].unique().tolist()
        lda_model.build_keyword_mapper(keywords = keyword_list, csv_path = f"data/keywordMapper/keyword_mapper_{campaign_code}.csv")
