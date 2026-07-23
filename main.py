
"""
Main script for processing keyword (portfolios) metrics.
"""

import os
import math
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

from ambiguityModel.LDA_model import LDA_Model

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


# ========================== Variables ==========================
global_clicks_matrix = None
global_impr_matrix = None
global_keyword_len_mapper = None
global_topic_entropy_mapper = None
global_lda_model = None


# ========================== Helper Functions ==========================
def worker_init(clicks_mat, impr_mat, len_mapper, entropy_mapper, lda_model):
    """初始化 Worker，將大資料掛載到記憶體中"""
    global global_clicks_matrix, global_impr_matrix
    global global_keyword_len_mapper, global_topic_entropy_mapper, global_lda_model
    
    global_clicks_matrix = clicks_mat
    global_impr_matrix = impr_mat
    global_keyword_len_mapper = len_mapper
    global_topic_entropy_mapper = entropy_mapper
    global_lda_model = lda_model

def chunk_iterable(iterable, size):
    """
    generate chunks of combinations to distribute to workers
    - iterable: an iterable data
    - size: the size of each chunk
    """
    it = iter(iterable)
    while True:
        chunk = tuple(itertools.islice(it, size))
        if not chunk:
            break
        yield chunk


def process_chunk(chunk_data):
    """
    chunk data
    - chunk_indices: array index of the combination
    - keyword_list: the entire keyword list
    """
    results = []

    chunk_indices, keyword_list = chunk_data
    
    for combo_indices in chunk_indices:
        # use index to compose the keyword portfolio
        keyword_portfolio = [keyword_list[i] for i in combo_indices]
        
        # calculate Avg. Length & Avg. Entropy
        avg_keyword_length = np.mean([global_keyword_len_mapper.get(k, 0) for k in keyword_portfolio])
        avg_topic_entropy = np.mean([global_topic_entropy_mapper.get(k, 0) for k in keyword_portfolio])
     
        # calculate Topic Entropy
        combined_tokens = set()
        for k in keyword_portfolio:
            cached_set = global_lda_model.preprocessed_cache.get(k, set())
            combined_tokens.update(cached_set)
            
        topic_entropy = global_lda_model.test_lda_model(list(combined_tokens))
        
        # calculate Avg CTR of keyword portfolio
        total_Click = np.sum(global_clicks_matrix[list(combo_indices), :])
        total_Impr = np.sum(global_impr_matrix[list(combo_indices), :])
        
        if total_Impr != 0:
            avg_CTR = total_Click / total_Impr
        else:
            avg_CTR = 0.0
        
        results.append({
            "keyword_portfolio": str(keyword_portfolio),
            "keyword_numbers": len(keyword_portfolio),
            "keyword_length": avg_keyword_length,
            "topic_entropy": topic_entropy,
            "average_topic_entropy": avg_topic_entropy,
            "avg_CTR": avg_CTR
        })
        
    return results

if __name__ == "__main__":

    # ========================= Main Entry Point =========================
    # MAC 用戶必須強制設定 spawn，防止 C 函式庫死鎖
    mp.set_start_method("spawn", force=True)

    # campaign types and codes
    campaign_sets = [("wireless", "3212-Wireless"), ("energy_saving", "3266-ES"), ("ai", "3160-AI")]

    # folder paths
    output_dir = "data/portfolio_metrics/"
    os.makedirs(output_dir, exist_ok=True)

    # model
    lda_model = LDA_Model(20)

    # worker settings
    workers = os.cpu_count() - 2

    # MAX_TRY is optional, (None, int)
    MAX_TRY = 100000
    chunk_size = 100000
    
    for campaign_type, campaign_code in campaign_sets:

        result_path = os.path.join(output_dir, f"{campaign_code}.csv")


        print(f"🔁 Starting processing {campaign_type} campaign.")

        # (1) Load necessary data
        google_df = pd.read_csv(f"data/clean_keywordPerformance/Cleaned_GA_{campaign_code}.csv")

        keyword_mapper_df = pd.read_csv(f"data/keywordMapper/keyword_mapper_{campaign_code}.csv")
        length_mapper = keyword_mapper_df.set_index("keyword")["keyword_length"].to_dict()
        entropy_mapper = keyword_mapper_df.set_index("keyword")["topic_entropy"].to_dict()


        # (2) Data preprocessing and matrix construction

        ## 1. Time Indexing (⚠️ Construct the col of orderym can transfer to data preprocessing)
        google_df['orderym'] = (google_df['Year'].astype(str) + google_df['Month'].astype(str).str.zfill(2)).astype(int)
        unique_orderym = sorted(google_df['orderym'].unique())
        time_to_idx = {yyyymm: i for i, yyyymm in enumerate(unique_orderym)}


        ## 2. Keyword Indexing
        keyword_list = google_df["Keyword"].unique().tolist()
        keyword_size = len(keyword_list)
        keyword_to_idx = {k: i for i, k in enumerate(keyword_list)}
        ### 2.1 Build Keyword Preprocessing Cache
        lda_model.build_keyword_cache(keyword_list)


        ## 3. Build NumPy Matrices for Clicks & Impressions
        ### 3.1 (Keyword, orderym) for click & impr.
        clicks_df = google_df.pivot(index='Keyword', columns='orderym', values='Clicks')
        impr_df   = google_df.pivot(index='Keyword', columns='orderym', values='Impr.')

        ### 3.2 Indexing with keyword_list and unique_orderym
        clicks_df = clicks_df.reindex(index=keyword_list, columns=unique_orderym)
        impr_df   = impr_df.reindex(index=keyword_list, columns=unique_orderym)

        ### 3.3 NumPy Matrices
        clicks_matrix = clicks_df.to_numpy()
        impr_matrix   = impr_df.to_numpy()

        print("Check Keyword:", keyword_list[0])
        print("Check Shape:\n", clicks_matrix.shape, "\n", impr_matrix.shape)
        print("Check First Data:\n", clicks_matrix[0], "\n", impr_matrix[0])


        # (3) Main Parellel Processing Procedure
        for N in range(1, keyword_size + 1):
            print(f"=== Processing N = {N} ===")
            start_time = pd.Timestamp.now()

            total_combinations = math.comb(keyword_size, N)
            if MAX_TRY != None:
                total_combinations = min(total_combinations, MAX_TRY)
            else:
                MAX_TRY = total_combinations
            total_chunks = math.ceil(total_combinations / chunk_size)
            
            index_combinations = itertools.combinations(range(keyword_size), N)
            processed_combinations = itertools.islice(index_combinations, MAX_TRY)

            # generate chunks of combinations to distribute to workers
            chunks = ((chunk, keyword_list) for chunk in chunk_iterable(processed_combinations, chunk_size))

            with mp.Pool(
                processes=workers,
                initializer=worker_init,
                initargs=(clicks_matrix, impr_matrix, length_mapper, entropy_mapper, lda_model)
            ) as pool:
                
                for chunk_res in tqdm(
                    pool.imap_unordered(process_chunk, chunks), 
                    total=total_chunks, 
                    desc=f"Portfolio Size {N}",
                    mininterval=1.0,
                    smoothing=0.1
                ):
                    if not chunk_res:
                        continue
                    
                    chunk_df = pd.DataFrame(chunk_res)
                    write_header = not os.path.exists(result_path)
                    
                    chunk_df.to_csv(
                        result_path, 
                        mode="a", 
                        index=False,
                        header=write_header,
                        encoding='utf-8-sig'
                    )
                    
            end_time = pd.Timestamp.now()
            print(f"Processing N = {N} took {end_time - start_time}")

        print("All combinations processed successfully!")