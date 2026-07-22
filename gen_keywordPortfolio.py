import os
import time
import math
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from LDA_model import LDA_Model
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ==========================================
# 全域變數 (Worker 專用，避免進程間複製資料)
# ==========================================
global_clicks_matrix = None
global_impr_matrix = None
global_keyword_len_mapper = None
global_topic_entropy_mapper = None
global_lda_model = None
global_preprocessed_dict = None  

def worker_init(clicks_mat, impr_mat, len_mapper, entropy_mapper, lda_model, preprocessed_dict):
    """初始化 Worker，將大資料掛載到記憶體中"""
    global global_clicks_matrix, global_impr_matrix
    global global_keyword_len_mapper, global_topic_entropy_mapper, global_lda_model, global_preprocessed_dict
    
    global_clicks_matrix = clicks_mat
    global_impr_matrix = impr_mat
    global_keyword_len_mapper = len_mapper
    global_topic_entropy_mapper = entropy_mapper
    global_lda_model = lda_model
    global_preprocessed_dict = preprocessed_dict

def chunk_iterable(iterable, size):
    """將龐大的組合產生器切割成指定大小的區塊"""
    it = iter(iterable)
    while True:
        chunk = tuple(itertools.islice(it, size))
        if not chunk:
            break
        yield chunk

def process_chunk(chunk_data):
    """Worker 處理邏輯：接收組合資料、運算、回傳結果"""
    # 這裡解包傳入的 tuple
    chunk_indices, keyword_list = chunk_data
    
    results = []
    
    for combo_indices in chunk_indices:
        # 還原關鍵字組合
        keyword_portfolio = [keyword_list[i] for i in combo_indices]
        
        # 1. 取得平均長度與平均 Entropy
        avg_keyword_length = np.mean([global_keyword_len_mapper.get(k, 0) for k in keyword_portfolio])
        avg_topic_entropy = np.mean([global_topic_entropy_mapper.get(k, 0) for k in keyword_portfolio])
        # print("bbbb", keyword_portfolio, avg_keyword_length, avg_topic_entropy)
     
        # 2. 計算 Document Topic Entropy (替換為極速版)
        combined_tokens = set()
        for k in keyword_portfolio:
            # 將組合內每個關鍵字的斷詞結果(Set)進行聯集，自動去除重複字詞
            combined_tokens.update(global_preprocessed_dict[k])
            
        # 轉回 List 傳入 fast_entropy_calc，全程在記憶體內執行
        document_topic_entropy = global_lda_model.fast_entropy_calc(list(combined_tokens))
        
        # 3. 極速計算 Avg CTR (利用 NumPy 矩陣垂直加總)        
        total_C = np.sum(global_clicks_matrix[list(combo_indices), :])
        total_I = np.sum(global_impr_matrix[list(combo_indices), :])
        
        # 避免分母為 0，計算整體的 CTR
        avg_CTR = total_C / total_I if total_I != 0 else 0.0
        
        results.append({
            "keyword_portfolio": str(keyword_portfolio), # 轉字串方便存 CSV
            "keyword_numbers": len(keyword_portfolio),
            "keyword_length": avg_keyword_length,
            "topic_entropy": document_topic_entropy,
            "average_topic_entropy": avg_topic_entropy,
            "avg_CTR": avg_CTR
        })
        
    return results


if __name__ == "__main__":
    # MAC 用戶必須強制設定 spawn，防止 C 函式庫死鎖
    mp.set_start_method("spawn", force=True)
    
    # Input campaign details
    ## Case 1
    # campaign_type = "energy_saving"
    # campaign_code = "3266-ESG"

    ## Case 2
    # campaign_type = "ai"
    # campaign_code = "3160-AI"

    ## Case 3
    # campaign_type = "wireless"
    # campaign_code = "3212-Wireless"

    for campaign_type, campaign_code in [("energy_saving", "3266-ESG"), ("ai", "3160-AI"), ("wireless", "3212-Wireless")]:

        print(f"Starting processing for campaign: {campaign_code}")

        # local path
        output_dir = f"Data_Analyzing/Regression_summary/{campaign_type}"

        os.makedirs(output_dir, exist_ok=True)
        csv_file_path = os.path.join(output_dir, f"Portfolio_{campaign_code}.csv")

        print(f"Loading data for {campaign_code}...")
        google_df = pd.read_csv(f"Data_Analyzing/Cleaned_google_ads/Cleaned_GA_{campaign_code}.csv")
        topic_entropy_df = pd.read_csv(f"LDA_Model/Models/20/keyword_topic_entropy_{campaign_code}.csv")

        # Mapper 轉換
        keyword_length_mapper = topic_entropy_df.set_index("keyword")["keyword_length"].to_dict()
        topic_entropy_mapper = topic_entropy_df.set_index("keyword")["topic_entropy"].to_dict()
        # print("aaaaa", topic_entropy_mapper)

        # --- 資料預處理與矩陣化 ---
        # 建立 Time Index (年月)
        google_df['orderym'] = (google_df['Year'].astype(str) + google_df['Month'].astype(str).str.zfill(2)).astype(int)
        unique_orderym = sorted(google_df['orderym'].unique())
        time_to_idx = {ym: i for i, ym in enumerate(unique_orderym)}

        # groupby Keyword and only save if total clicks >= click threshold
        clicks_threshold = google_df["orderym"].nunique()
        google_df = google_df.groupby("Keyword").filter(lambda x: x["Clicks"].sum() >= clicks_threshold)

        # 建立 Keyword Index
        keyword_list = google_df["Keyword"].unique().tolist()
        keyword_size = len(keyword_list)
        keyword_to_idx = {k: i for i, k in enumerate(keyword_list)}
        
        # 建立純 NumPy 矩陣 (Rows: Keywords, Cols: Time)
        K_length = len(keyword_list)
        T_length = len(unique_orderym)
        clicks_matrix = np.zeros((K_length, T_length))
        impr_matrix = np.zeros((K_length, T_length))

        print("Building NumPy Matrices...")
        for _, row in google_df.iterrows():
            k_idx = keyword_to_idx.get(row['Keyword'])
            t_idx = time_to_idx.get(row['orderym'])
            if k_idx is not None and t_idx is not None:
                clicks_matrix[k_idx, t_idx] += row['Clicks']
                impr_matrix[k_idx, t_idx] += row['Impr.']

        # 載入模型 (請確認有先 import LDA_Model 並進行實例化)
        lda_model = LDA_Model(20)
        lda_model.load_model_to_memory() # 依照你原本架構載入模型

        preprocessed_keywords_dict = {}
        for k in keyword_list:
            parsed_str = lda_model.preprocess(k)
            # 直接存成 Set，方便後續在 Worker 裡面做聯集
            preprocessed_keywords_dict[k] = set(parsed_str.split())

        workers = os.cpu_count() - 2
        chunk_size = 100000  
        MAX_TRY = 100000

        start = 1

        for N in range(start, keyword_size + 1):
            print(f"=== Processing N = {N} ===")
            total_combinations = math.comb(keyword_size, N)
            actual_combinations_to_run = min(total_combinations, MAX_TRY)
            
            total_chunks = math.ceil(actual_combinations_to_run / chunk_size)
            
            index_combinations = itertools.combinations(range(keyword_size), N)
            limited_combinations = itertools.islice(index_combinations, MAX_TRY)
            
            chunk_gen = ((chunk, keyword_list) for chunk in chunk_iterable(limited_combinations, chunk_size))

            with mp.Pool(
                processes=workers,
                initializer=worker_init,
                initargs=(clicks_matrix, impr_matrix, keyword_length_mapper, topic_entropy_mapper, lda_model, preprocessed_keywords_dict)
            ) as pool:
                
                for chunk_res in tqdm(
                    pool.imap_unordered(process_chunk, chunk_gen), 
                    total=total_chunks, 
                    desc=f"Portfolio Size {N}",
                    mininterval=1.0,
                    smoothing=0.1
                ):
                    if not chunk_res:
                        continue
                    
                    chunk_df = pd.DataFrame(chunk_res)
                    write_header = not os.path.exists(csv_file_path)
                    
                    chunk_df.to_csv(
                        csv_file_path, 
                        mode="a", 
                        index=False,
                        header=write_header,
                        encoding='utf-8-sig'
                    )

        print("All combinations processed successfully!")