import os
import pandas as pd
import statsmodels.api as sm

class RegressionModel:
    def __init__(self):
        pass


    def regressionAnalysis(
            self, 
            df:pd.DataFrame, 
            output_path: str,
            X_col: str | list[str], 
            Y_col: str, 
            M_col: str = None
        ) -> None:


        if M_col is None:

            print("Regression Analyzing without Moderator...")

            # variables
            X = df[X_col].copy()
            Y = df[Y_col].copy()

            # OLS model
            X = sm.add_constant(X)
            ols_model = sm.OLS(Y, X).fit()

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(f"{output_path}", "w") as f:
                f.write(ols_model.summary().as_text())

        else:

            print("Regression Analyzing with Moderator...")

            # variables
            X = df[X_col].copy()
            Y = df[Y_col].copy()
            M = df[M_col].copy()

            # moderation
            if isinstance(X, pd.DataFrame):
                Moderation = X.multiply(M, axis=0)
                Moderation.columns = [f"{col}_x_{M.name}" for col in Moderation.columns]
            else:
                Moderation = X * M
                Moderation.name = f"{X.name}_x_{M.name}"

            X_combined = pd.concat([X, M, Moderation], axis=1)

            # OLS model with moderator
            X_combined = sm.add_constant(X_combined)
            ols_model_with_moderator = sm.OLS(Y, X_combined).fit()

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(f"{output_path}", "w") as f:
                f.write(ols_model_with_moderator.summary().as_text())


# if __name__== "__main__":

#     regression_model = RegressionModel()
#     # campaign_sets = [("wireless", "3212-Wireless"), ("energy_saving", "3266-ES"), ("ai", "3160-AI")]
#     campaign_sets = [("wireless", "3212-Wireless")]

#     for campaign_code, _ in campaign_sets:

#         output_dir = "data/portfolio_metrics/"
#         result_path = os.path.join(output_dir, f"{campaign_code}.csv")

#         print("🔁 Performing Regression Analysis...")
#         original_df = pd.read_csv(result_path, usecols=['keyword_numbers', 'keyword_length', 'topic_entropy', 'average_topic_entropy', 'avg_CTR'])

#         # 1. Hypothesis One
#         # - X: topic entropy
#         # - Y: avg. CTR
#         H1_df = original_df[(original_df['keyword_numbers'] == 1)].copy()
#         print("H1_df shape:", H1_df.shape)

#         regression_model.regressionAnalysis(
#             df=H1_df,
#             output_path=f"data/regression_results/{campaign_code}/H1_regression_results.txt",
#             X_col=['topic_entropy'],
#             Y_col='avg_CTR',
#             M_col=None
#         )
#         H1_df = None # clean up memory


#         # 2.1 Hypothesis Two (Overall Topic Entropy, OTE)
#         # - X: topic entropy
#         # - Y: avg. CTR
#         H2_df = original_df[(original_df['keyword_numbers'] != 1)].copy()
#         print("H2_df shape:", H2_df.shape)

#         regression_model.regressionAnalysis(
#             df=H2_df,
#             output_path=f"data/regression_results/{campaign_code}/H2_regression_results_OTE.txt",
#             X_col=['topic_entropy'],
#             Y_col='avg_CTR',
#             M_col=None
#         )

#         # 2.2 Hypothesis Two (Average Topic Entropy, ATE)
#         # - X: average_topic entropy
#         # - Y: avg. CTR
#         regression_model.regressionAnalysis(
#             df=H2_df,
#             output_path=f"data/regression_results/{campaign_code}/H2_regression_results_ATE.txt",
#             X_col=['average_topic_entropy'],
#             Y_col='avg_CTR',
#             M_col=None
#         )

#         H2_df = None # clean up memory


#         # 3. Hypothesis Three
#         # - X: topic entropy
#         # - Y: avg. CTR
#         # - M: keyword length
#         H3_df = original_df[(original_df['keyword_numbers'] == 1)].copy()
#         print("H3_df shape:", H3_df.shape)

#         regression_model.regressionAnalysis(
#             df=H3_df,
#             output_path=f"data/regression_results/{campaign_code}/H3_regression_results.txt",
#             X_col=['topic_entropy'],
#             Y_col='avg_CTR',
#             M_col='keyword_length'
#         )
#         H3_df = None # clean up memory


#         # 4. Hypothesis Four (Overall Topic Entropy, OTE)
#         # - X: topic entropy
#         # - Y: avg. CTR
#         # - M: keyword length
#         H4_df = original_df[(original_df['keyword_numbers'] != 1)].copy()
#         print("H4_df shape:", H4_df.shape)

#         regression_model.regressionAnalysis(
#             df=H4_df,
#             output_path=f"data/regression_results/{campaign_code}/H4_regression_results_OTE.txt",
#             X_col=['topic_entropy'],
#             Y_col='avg_CTR',
#             M_col='keyword_length'
#         )

#         # 4.2 Hypothesis Four (Average Topic Entropy, ATE)
#         # - X: average topic entropy
#         # - Y: avg. CTR
#         # - M: keyword length
#         regression_model.regressionAnalysis(
#             df=H4_df,
#             output_path=f"data/regression_results/{campaign_code}/H4_regression_results_ATE.txt",
#             X_col=['average_topic_entropy'],
#             Y_col='avg_CTR',
#             M_col='keyword_length'
#         )

#         H4_df = None # clean up memory
