import os
import base64
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS
import plotly.express as px


df_em = pd.read_excel("plik_pretest_filmy_caly.xlsx", sheet_name="Arkusz1")
df_img = pd.read_excel("obrazy_skompresowane.xlsx", sheet_name="Arkusz1")


df = pd.merge(
    df_em,
    df_img[["Podpis"]].drop_duplicates(),
    left_on="Film",
    right_on="Podpis",
    how="left"
)


m_cols = [c for c in df.columns if c.endswith("_M")]
X_scaled = StandardScaler().fit_transform(df[m_cols])


mds = MDS(n_components=2, random_state=42, normalized_stress="auto")
coords = mds.fit_transform(X_scaled)

df["MDS_1"] = coords[:, 0]
df["MDS_2"] = coords[:, 1]


df["Dominująca_emocja"] = (
    df[m_cols]
    .idxmax(axis=1)
    .str.replace("_M", "", regex=False)
)


def get_img_uri(film_id):
    folder = "obrazy"
    for ext in [".png", ".jpg", ".jpeg", ".webp"]:
        path = os.path.join(folder, f"{film_id}{ext}")
        if os.path.exists(path):
            mime = "jpeg" if ext in [".jpg", ".jpeg"] else ext.lstrip(".")
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"<br><img src='data:image/{mime};base64,{b64}' width='140' style='margin-top:6px;border-radius:4px;'>"
    return ""

df["Podgląd_obrazu"] = df["Film"].apply(get_img_uri)


def make_hover_text(row):
    top_emotions = sorted(
        [(c.replace("_M", ""), row[c], row[c.replace("_M", "_SD")]) for c in m_cols],
        key=lambda x: x[1],
        reverse=True
    )[:4]
    em_lines = "<br>".join(
        [f"• {name}: M={m:.2f} (SD={sd:.2f})" for name, m, sd in top_emotions]
    )
    return (
        f"<b>Bodziec: {row['Film']}</b><br>"
        f"Dominująca: {row['Dominująca_emocja']}<br>"
        f"MDS1: {row['MDS_1']:.2f}, MDS2: {row['MDS_2']:.2f}<br><br>"
        f"<b>Najwyższe średnie:</b><br>{em_lines}"
        f"{row['Podgląd_obrazu']}"
    )

df["hover_html"] = df.apply(make_hover_text, axis=1)


fig = px.scatter(
    df,
    x="MDS_1",
    y="MDS_2",
    color="Dominująca_emocja",
    text="Film",
    custom_data=["hover_html"],
    title="Dwuwymiarowa mapa bodźców eksperymentalnych (MDS)"
)

fig.update_traces(
    textposition="top center",
    marker=dict(size=11, line=dict(width=1, color="DarkSlateGrey")),
    hovertemplate="%{customdata[0]}<extra></extra>"
)

fig.update_layout(
    xaxis_title="Wymiar MDS 1",
    yaxis_title="Wymiar MDS 2",
    hovermode="closest",
    template="plotly_white",
    height=700
)


fig.write_html("mapa_mds.html", include_plotlyjs="cdn")
print("Zapisano plik mapa_mds.html")
