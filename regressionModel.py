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


