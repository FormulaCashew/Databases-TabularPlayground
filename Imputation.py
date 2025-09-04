# %%
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


CSV_PATH = "datos_filtrados.csv"
PATH_TO_IMAGES = "./figures"
SEP = ","
N_SAMPLE = 50000
STRATIFY_BY = None
RANDOM_STATE = 42

# %%
def impute_data(df, method='mean', k_neighbors=5):
    df_imputed = df.copy()
    # Numeric columns
    num_cols = df_imputed.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        if method == 'knn':
            # KNN imputation for numeric
            imp_num = KNNImputer(n_neighbors=k_neighbors)
            df_imputed[num_cols] = imp_num.fit_transform(df_imputed[num_cols])
        else:
            # SimpleImputer for (mean/median)
            imp_num = SimpleImputer(strategy=method)
            df_imputed[num_cols] = imp_num.fit_transform(df_imputed[num_cols])
    # Categorical columns
    cat_cols = df_imputed.select_dtypes(exclude=[np.number]).columns
    if len(cat_cols) > 0:
        if method == 'knn':
            print("KNN imputation works best for numerical data. Consider encoding categorical columns before imputation.")
        else:
            # SimpleImputer for categorical columns (most frequent)
            imp_cat = SimpleImputer(strategy='most_frequent')
            df_imputed[cat_cols] = imp_cat.fit_transform(df_imputed[cat_cols])
    return df_imputed

def normalize_data(df):
    scaler = StandardScaler()
    df_normalized = df.copy()
    df_normalized[:] = scaler.fit_transform(df_normalized)
    return df_normalized

def normalize(df):
    df_norm = df.copy()
    num_cols = df_norm.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        scaler = StandardScaler()
        df_norm[num_cols] = scaler.fit_transform(df_norm[num_cols])

    return df_norm

def column_resume(df):
    info = []
    for col in df.columns:
        missing = df[col].isna().sum()
        info.append({
            "Column": col,
            "dtype": str(df[col].dtype),
            "Missing": missing,
            "% missing": 100*missing/len(df)
        })
    return pd.DataFrame(info)

def subsample(df, col, n, qbins=20, random_state=42):
    if len(df) <= n:
        return df.copy()
    df_nan = df[df[col].isna()]
    df_non = df[~df[col].isna()]
    df_non["_bin"] = pd.qcut(df_non[col], q=qbins, labels=False, duplicates="drop")

    total = len(df)
    prop_non = len(df_non)/total
    n_non = int(round(n*prop_non))
    n_nan = n - n_non

    muestra = []
    for _, g in df_non.groupby("_bin"):
        frac = len(g)/len(df_non)
        take = int(round(n_non*frac))
        if take > 0:
            muestra.append(g.sample(n=min(take, len(g)), random_state=random_state))
    df_sub = pd.concat(muestra)

    if n_nan > 0 and len(df_nan) > 0:
        df_sub = pd.concat([df_sub, df_nan.sample(n=min(n_nan, len(df_nan)), random_state=random_state)])

    return df_sub.drop(columns=["_bin"], errors="ignore")

def plot_box_hist(df, cols, prefix="", save_path=None):
    for c in cols:
        datos = pd.to_numeric(df[c], errors="coerce").dropna()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.boxplot(y=datos, ax=axes[0])
        axes[0].set_title(f"{prefix} Boxplot - {c}")
        sns.histplot(datos, bins=40, kde=True, ax=axes[1])
        axes[1].set_title(f"{prefix} Histogram - {c}")
        plt.suptitle(f"{c} distribution", fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_{c}.png", format="png", dpi=300)  # You can change format to 'jpg' if you prefer
            print(f"Saved figure for {c} as {save_path}_{c}.png")
            
        plt.show()

def compare_2df_hist(df1, df2, cols, labels, title_prefix="", save_path=None):
    for c in cols:
        d1 = pd.to_numeric(df1[c], errors="coerce").dropna()
        d2 = pd.to_numeric(df2[c], errors="coerce").dropna()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        sns.histplot(d1, bins=40, kde=True, ax=axes[0], color="blue", alpha=0.5)
        axes[0].set_title(f"{labels[0]} - {c}")

        sns.histplot(d2, bins=40, kde=True, ax=axes[1], color="green", alpha=0.5)
        axes[1].set_title(f"{labels[1]} - {c}")

        plt.suptitle(f"{title_prefix} {c}", fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_{c}.png", format="png", dpi=300)  # You can change format to 'jpg' if you prefer
            print(f"Saved figure for {c} as {save_path}_{c}.png")
            
        plt.show()

def compare_2df_box(df1, df2, cols, labels, title_prefix="", save_path=None):
    for c in cols:
        # drop NaN
        d1 = pd.to_numeric(df1[c], errors="coerce").dropna()
        d2 = pd.to_numeric(df2[c], errors="coerce").dropna()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        sns.boxplot(x=d1, ax=axes[0], color="blue", width=0.5)
        axes[0].set_title(f"{labels[0]} - {c}")
        axes[0].set_xlabel(c)
        
        sns.boxplot(x=d2, ax=axes[1], color="green", width=0.5)
        axes[1].set_title(f"{labels[1]} - {c}")
        axes[1].set_xlabel(c)
        
        plt.suptitle(f"{title_prefix} {c}", fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_{c}.png", format="png", dpi=300)  # You can change format to 'jpg' if you prefer
            print(f"Saved figure for {c} as {save_path}_{c}.png")
            
        plt.show()


# %%
#db_file = 'midataset.sqlite'
#df = load_data_from_sqlite(db_file)
df = pd.read_csv(CSV_PATH, sep=SEP)

print("\Column Resume:")
print(column_resume(df))

# %%
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not num_cols:
    raise ValueError("No numeric columns")
cols_graph = num_cols[:4]
plot_box_hist(df, cols_graph, "Starting Dataframe", save_path="{PATH_TO_IMAGES}/starting_dataframe_")

# %%
if STRATIFY_BY is None:
    STRATIFY_BY = num_cols[0]
print(f"Using {STRATIFY_BY} for stratification")

# %%
df_sub = subsample(df, STRATIFY_BY, N_SAMPLE, random_state=RANDOM_STATE)
print("Subsample:", df_sub.shape)
train, df_subsam = train_test_split(df, test_size=0.05, stratify=None)

# %%
compare_2df_hist(df, df_subsam, df, cols_graph, save_path="{PATH_TO_IMAGES}/hist_original_subsampled_")
compare_2df_box(df, df_subsam, df, cols_graph, save_path="{PATH_TO_IMAGES}/box_original_subsampled_")

# %%
df_mean = impute_data(df_subsam, method='mean')
df_knn = impute_data(df_subsam, method='knn', k_neighbors=3)

# %%
compare_2df_hist(df_knn, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/hist_imputed-knn_subsampled_")
compare_2df_box(df_knn, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-knn_subsampled_")

# %%
compare_2df_hist(df_mean, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/hist_imputed-mean_subsampled_")
compare_2df_box(df_mean, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-mean_subsampled_")

# %%
df_norm_mean = normalize(df_mean)
df_norm_knn = normalize(df_knn)

# %%
compare_2df_hist(df_norm_knn, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-norm-knn_subsampled_")
compare_2df_box(df_norm_knn, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-norm-knn_subsampled_")

# %%
compare_2df_hist(df_norm_mean, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-norm-mean_subsampled_")
compare_2df_box(df_norm_mean, df_subsam, df_subsam, cols_graph, save_path="{PATH_TO_IMAGES}/box_imputed-norm-mean_subsampled_")

# %%
df_sub.to_csv("subsample.csv", index=False)
df_knn.to_csv("immputed_subsample_knn.csv", index=False)
df_norm_knn.to_csv("normalized_imputed_subsample_knn.csv", index=False)


