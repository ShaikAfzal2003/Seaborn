import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Seaborn Operations", layout="wide")

df = pd.read_csv("ODI Cricket Data new.csv")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

tab_data, tab_style, tab_uni, tab_bi_reg, tab_cat, tab_matrix, tab_pair_rel = st.tabs(
    ["Data",
     "Style (1-4)",
     "Univariate (5-10)",
     "Bivariate & Regression (11-17)",
     "Categorical (18-25)",
     "Matrix (26-27)",
     "Pairwise & Relational (28-30)"]
)

# ---------------- DATA TAB ----------------
with tab_data:
    st.subheader("Dataset Preview")
    st.write(df.head())
    st.subheader("Shape")
    st.write(df.shape)
    st.subheader("Numeric Columns")
    st.write(numeric_cols)
    st.subheader("Categorical Columns")
    st.write(categorical_cols)

# ---------------- STYLE (1–4) ----------------
with tab_style:
    st.subheader("Seaborn Style Operations")
    st.write("Operation 1: sns.set_theme()")
    sns.set_theme()

    style_choice = st.selectbox(
        "Operation 2: sns.set_style(style)",
        ["darkgrid", "whitegrid", "white", "dark", "ticks"],
        key="style_choice"
    )
    sns.set_style(style_choice)

    context_choice = st.selectbox(
        "Operation 3: sns.set_context(context)",
        ["paper", "notebook", "talk", "poster"],
        key="context_choice"
    )
    sns.set_context(context_choice)

    palette_choice = st.selectbox(
        "Operation 4: sns.set_palette(palette)",
        ["deep", "muted", "bright", "pastel", "dark", "colorblind", "viridis", "magma", "husl"],
        key="palette_choice"
    )
    sns.set_palette(palette_choice)

    if len(numeric_cols) >= 2:
        fig_s, ax_s = plt.subplots()
        sns.scatterplot(data=df, x=numeric_cols[0], y=numeric_cols[1], ax=ax_s)
        st.pyplot(fig_s)
    else:
        st.write("Need at least two numeric columns to preview style")

# ---------------- UNIVARIATE (5–10) ----------------
with tab_uni:
    st.subheader("Univariate Distribution Operations")
    if len(numeric_cols) > 0:
        col_uni = st.selectbox(
            "Select numeric column for operations 5-10",
            numeric_cols,
            key="uni_num"
        )
        series = df[col_uni].dropna()

        fig1, ax1 = plt.subplots()
        st.write("Operation 5: sns.histplot")
        sns.histplot(series, kde=False, ax=ax1)
        st.pyplot(fig1)

        fig2, ax2 = plt.subplots()
        st.write("Operation 6: sns.kdeplot")
        sns.kdeplot(series, fill=True, ax=ax2)
        st.pyplot(fig2)

        fig3, ax3 = plt.subplots()
        st.write("Operation 7: sns.ecdfplot")
        sns.ecdfplot(series, ax=ax3)
        st.pyplot(fig3)

        st.write("Operation 8: sns.displot(kind='hist')")
        g1 = sns.displot(series, kind="hist")
        st.pyplot(g1.fig)

        st.write("Operation 9: sns.displot(kind='kde')")
        g2 = sns.displot(series, kind="kde")
        st.pyplot(g2.fig)

        st.write("Operation 10: sns.displot(kind='ecdf')")
        g3 = sns.displot(series, kind="ecdf")
        st.pyplot(g3.fig)
    else:
        st.write("No numeric columns available for univariate operations")

# ---------------- BIVARIATE & REGRESSION (11–17) ----------------
with tab_bi_reg:
    st.subheader("Bivariate and Regression Operations")
    if len(numeric_cols) >= 2:
        x_bi = st.selectbox(
            "X axis for operations 11-17",
            numeric_cols,
            key="bi_x"
        )
        y_bi = st.selectbox(
            "Y axis for operations 11-17",
            numeric_cols,
            index=1 if len(numeric_cols) > 1 else 0,
            key="bi_y"
        )
        hue_opts = ["None"] + categorical_cols
        hue_sel = st.selectbox(
            "Hue (for some operations)",
            hue_opts,
            key="bi_hue"
        )
        hue_arg = hue_sel if hue_sel != "None" else None

        data_xy = df[[x_bi, y_bi] + ([hue_arg] if hue_arg else [])].dropna()

        fig11, ax11 = plt.subplots()
        st.write("Operation 11: sns.scatterplot")
        sns.scatterplot(data=data_xy, x=x_bi, y=y_bi, hue=hue_arg, ax=ax11)
        st.pyplot(fig11)

        fig12, ax12 = plt.subplots()
        st.write("Operation 12: sns.lineplot")
        sns.lineplot(data=data_xy, x=x_bi, y=y_bi, hue=hue_arg, ax=ax12)
        st.pyplot(fig12)

        st.write("Operation 13: sns.jointplot(kind='scatter')")
        j1 = sns.jointplot(data=data_xy, x=x_bi, y=y_bi, kind="scatter")
        st.pyplot(j1.fig)

        st.write("Operation 14: sns.jointplot(kind='kde')")
        j2 = sns.jointplot(data=data_xy, x=x_bi, y=y_bi, kind="kde")
        st.pyplot(j2.fig)

        fig15, ax15 = plt.subplots()
        st.write("Operation 15: sns.regplot")
        sns.regplot(data=data_xy, x=x_bi, y=y_bi, ax=ax15)
        st.pyplot(fig15)

        fig16, ax16 = plt.subplots()
        st.write("Operation 16: sns.residplot")
        sns.residplot(data=data_xy, x=x_bi, y=y_bi, ax=ax16)
        st.pyplot(fig16)

        st.write("Operation 17: sns.lmplot")
        if hue_arg is not None:
            l1 = sns.lmplot(data=data_xy, x=x_bi, y=y_bi, hue=hue_arg)
        else:
            l1 = sns.lmplot(data=data_xy, x=x_bi, y=y_bi)
        st.pyplot(l1.fig)
    else:
        st.write("Need at least two numeric columns for bivariate and regression operations")

# ---------------- CATEGORICAL (18–25) ----------------
with tab_cat:
    st.subheader("Categorical Operations")
    try:
        if len(categorical_cols) > 0 and len(numeric_cols) > 0:
            x_cat = st.selectbox(
                "Categorical X for operations 18-25",
                categorical_cols,
                key="cat_x"
            )
            y_cat = st.selectbox(
                "Numeric Y for operations 18-25",
                numeric_cols,
                key="cat_y"
            )
            hue_cat_opts = ["None"] + categorical_cols
            hue_cat_sel = st.selectbox(
                "Hue",
                hue_cat_opts,
                key="cat_hue"
            )
            hue_cat = hue_cat_sel if hue_cat_sel != "None" else None

            cols_for_cat = [x_cat, y_cat] + ([hue_cat] if hue_cat else [])
            df_cat = df[cols_for_cat].dropna()

            fig18, ax18 = plt.subplots()
            st.write("Operation 18: sns.countplot")
            sns.countplot(data=df, x=x_cat, hue=hue_cat, ax=ax18)
            st.pyplot(fig18)

            fig19, ax19 = plt.subplots()
            st.write("Operation 19: sns.barplot")
            sns.barplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, ax=ax19)
            st.pyplot(fig19)

            fig20, ax20 = plt.subplots()
            st.write("Operation 20: sns.pointplot")
            sns.pointplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, ax=ax20)
            st.pyplot(fig20)

            fig21, ax21 = plt.subplots()
            st.write("Operation 21: sns.boxplot")
            sns.boxplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, ax=ax21)
            st.pyplot(fig21)

            fig22, ax22 = plt.subplots()
            st.write("Operation 22: sns.violinplot")
            sns.violinplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, ax=ax22)
            st.pyplot(fig22)

            fig23, ax23 = plt.subplots()
            st.write("Operation 23: sns.stripplot")
            sns.stripplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, dodge=True, ax=ax23)
            st.pyplot(fig23)

            fig24, ax24 = plt.subplots()
            st.write("Operation 24: sns.swarmplot")
            try:
                sns.swarmplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, dodge=True, ax=ax24)
                st.pyplot(fig24)
            except Exception as e_swarm:
                st.warning(f"Swarmplot could not be rendered: {e_swarm}")

            st.write("Operation 25: sns.catplot(kind='box')")
            g_cat = sns.catplot(data=df_cat, x=x_cat, y=y_cat, hue=hue_cat, kind="box")
            st.pyplot(g_cat.fig)
        else:
            st.write("Need at least one categorical and one numeric column for categorical operations")
    except Exception as e:
        st.error(f"Error in categorical plots: {e}")

# ---------------- MATRIX (26–27) ----------------
with tab_matrix:
    st.subheader("Matrix and Correlation Operations")
    try:
        if len(numeric_cols) > 0:
            corr = df[numeric_cols].corr().fillna(0)

            fig26, ax26 = plt.subplots()
            st.write("Operation 26: sns.heatmap (annot=True)")
            sns.heatmap(corr, annot=True, ax=ax26)
            st.pyplot(fig26)

            fig27, ax27 = plt.subplots()
            st.write("Operation 27: sns.heatmap (different cmap='coolwarm')")
            sns.heatmap(corr, cmap="coolwarm", ax=ax27)
            st.pyplot(fig27)
        else:
            st.write("No numeric columns available for matrix operations")
    except Exception as e:
        st.error(f"Error in matrix plots: {e}")

# ---------------- PAIRWISE & RELATIONAL (28–30) ----------------
with tab_pair_rel:
    st.subheader("Pairwise and Relational Operations")
    try:
        if len(numeric_cols) >= 2:
            num_for_pair = numeric_cols[:min(5, len(numeric_cols))]

            st.write("Operation 28: sns.pairplot")
            g_pair = sns.pairplot(df[num_for_pair].dropna())
            st.pyplot(g_pair.fig)

            x_rel = st.selectbox(
                "X axis for Operation 29 and 30",
                num_for_pair,
                key="rel_x"
            )
            y_rel = st.selectbox(
                "Y axis for Operation 29 and 30",
                num_for_pair,
                index=1 if len(num_for_pair) > 1 else 0,
                key="rel_y"
            )
            hue_rel_opts = ["None"] + categorical_cols
            hue_rel_sel = st.selectbox(
                "Hue for Operation 29 and 30",
                hue_rel_opts,
                key="rel_hue"
            )
            hue_rel = hue_rel_sel if hue_rel_sel != "None" else None

            cols_rel = [x_rel, y_rel] + ([hue_rel] if hue_rel else [])
            data_rel = df[cols_rel].dropna()

            st.write("Operation 29: sns.relplot(kind='scatter')")
            g_rel1 = sns.relplot(data=data_rel, x=x_rel, y=y_rel, hue=hue_rel, kind="scatter")
            st.pyplot(g_rel1.fig)

            st.write("Operation 30: sns.relplot(kind='line')")
            g_rel2 = sns.relplot(data=data_rel, x=x_rel, y=y_rel, hue=hue_rel, kind="line")
            st.pyplot(g_rel2.fig)
        else:
            st.write("Need at least two numeric columns for pairwise and relational operations")
    except Exception as e:
        st.error(f"Error in pairwise/relational plots: {e}")
