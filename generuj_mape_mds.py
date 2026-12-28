import os
import json
import base64
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS
import plotly.graph_objects as go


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
sd_cols = [c for c in df.columns if c.endswith("_SD")]
emotions = [c.replace("_M", "") for c in m_cols]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[m_cols])


mds = MDS(n_components=2, random_state=42, normalized_stress="auto")
coords = mds.fit_transform(X_scaled)

df["MDS_1"] = coords[:, 0]
df["MDS_2"] = coords[:, 1]


df["Dominująca_emocja"] = df[m_cols].idxmax(axis=1).str.replace("_M", "", regex=False)
df["Max_M"] = df[m_cols].max(axis=1)
df["Średnia_emocji_M"] = df[m_cols].mean(axis=1)
df["SD_emocji_M"] = df[m_cols].std(axis=1, ddof=1)


def load_small_image_data_uri(film_id):
    folder = "obrazy"
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        path = os.path.join(folder, f"{film_id}{ext}")
        if os.path.exists(path):
            mime = "jpeg" if ext in [".jpg", ".jpeg"] else ext.lstrip(".")
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/{mime};base64,{b64}"
    return ""


records = []
hover_texts = []

for idx, row in df.iterrows():
    img_uri = load_small_image_data_uri(row["Film"])
    em_stats = []
    for em in emotions:
        m_val = float(row[f"{em}_M"])
        sd_val = float(row[f"{em}_SD"])
        em_stats.append({"emotion": em, "mean": m_val, "sd": sd_val})
    em_stats_sorted = sorted(em_stats, key=lambda x: x["mean"], reverse=True)

    records.append({
        "film": str(row["Film"]),
        "dominant": str(row["Dominująca_emocja"]),
        "mds1": round(float(row["MDS_1"]), 3),
        "mds2": round(float(row["MDS_2"]), 3),
        "mean_all": round(float(row["Średnia_emocji_M"]), 2),
        "sd_all": round(float(row["SD_emocji_M"]), 2),
        "max_m": round(float(row["Max_M"]), 2),
        "img_uri": img_uri,
        "emotions": em_stats_sorted
    })

    top3_str = ", ".join([f"{e['emotion']}: {e['mean']:.2f}" for e in em_stats_sorted[:3]])
    hover_texts.append(
        f"<b>{row['Film']}</b> ({row['Dominująca_emocja']})<br>"
        f"MDS1: {row['MDS_1']:.2f} | MDS2: {row['MDS_2']:.2f}<br>"
        f"Śr. emocji: {row['Średnia_emocji_M']:.2f} (SD={row['SD_emocji_M']:.2f})<br>"
        f"Top 3: {top3_str}"
    )


palette = {
    "Radość": "#4361ee",
    "Duma": "#e63946",
    "Smutek": "#0096c7",
    "Strach": "#7209b7",
    "Wstyd": "#00b4d8",
    "Wstręt": "#f4a261",
    "Zaskoczenie": "#f72585",
    "Złość": "#8ac926",
    "Żal": "#6c757d"
}

fig = go.Figure()

for em_name, grp in df.groupby("Dominująca_emocja"):
    idxs = grp.index.tolist()
    fig.add_trace(go.Scatter(
        x=grp["MDS_1"],
        y=grp["MDS_2"],
        mode="markers+text",
        name=em_name,
        text=grp["Film"],
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(
            size=11,
            color=palette.get(em_name, "#333333"),
            line=dict(width=1, color="#222222")
        ),
        customdata=idxs,
        hovertext=[hover_texts[i] for i in idxs],
        hovertemplate="%{hovertext}<extra></extra>"
    ))

fig.update_layout(
    title="Dwuwymiarowa mapa bodźców eksperymentalnych (MDS)",
    xaxis_title="Wymiar MDS 1",
    yaxis_title="Wymiar MDS 2",
    hovermode="closest",
    template="plotly_white",
    height=640,
    margin=dict(l=50, r=20, t=55, b=50),
    legend=dict(title="Dominująca emocja")
)

plot_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

mds_params = {
    "n_components": 2,
    "n_stimuli": int(len(df)),
    "n_emotions": int(len(emotions)),
    "stress": round(float(mds.stress_), 4),
    "n_iter": int(mds.n_iter_),
    "preprocessing": "StandardScaler (z-score) na średnich *_M",
    "metric": "Euklidesowa (2D MDS)"
}

html_page = f"""<!doctype html>
<html lang="pl">
<head>
  <meta charset="utf-8">
  <title>Mapa MDS — CineStim</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 16px;
      background: #f8f9fa;
      color: #1f2937;
    }}
    .params-bar {{
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      font-size: 13px;
    }}
    .main-grid {{
      display: grid;
      grid-template-columns: 1fr 310px;
      gap: 16px;
      align-items: start;
    }}
    @media (max-width: 900px) {{
      .main-grid {{ grid-template-columns: 1fr; }}
    }}
    .chart-box, .inspector {{
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 10px;
    }}
    .inspector {{
      padding: 14px;
      font-size: 13px;
    }}
    .thumb-wrap {{
      text-align: center;
      margin: 10px 0;
      min-height: 70px;
    }}
    .thumb-wrap img {{
      width: 110px;
      height: auto;
      border-radius: 6px;
      border: 1px solid #d1d5db;
    }}
    .stat-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      background: #f3f4f6;
      padding: 8px;
      border-radius: 6px;
      margin-bottom: 10px;
      font-size: 12px;
    }}
    .em-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    .em-table th, .em-table td {{
      padding: 4px 6px;
      border-bottom: 1px solid #f1f5f9;
      text-align: left;
    }}
    .em-table th:last-child, .em-table td:last-child {{
      text-align: right;
    }}
  </style>
</head>
<body>
  <div class="params-bar">
    <div><strong>Parametry MDS:</strong> 2 wymiary | {mds_params["n_stimuli"]} bodźców | {mds_params["n_emotions"]} emocji</div>
    <div><strong>Stress:</strong> {mds_params["stress"]}</div>
    <div><strong>Iteracje:</strong> {mds_params["n_iter"]}</div>
    <div><strong>Standaryzacja:</strong> {mds_params["preprocessing"]}</div>
  </div>

  <div class="main-grid">
    <div class="chart-box">
      {plot_html}
    </div>
    <div class="inspector" id="inspector">
      <h3 style="margin:0 0 4px 0;">Podgląd bodźca</h3>
      <div style="color:#6b7280;font-size:12px;">Najedź lub kliknij punkt na mapie</div>
      <div id="details"></div>
    </div>
  </div>

  <script>
    const data = {json.dumps(records, ensure_ascii=False)};

    function renderInspector(rec) {{
      const imgHtml = rec.img_uri
        ? `<div class="thumb-wrap"><img src="${{rec.img_uri}}" alt="${{rec.film}}"></div>`
        : `<div class="thumb-wrap" style="color:#9ca3af;font-size:12px;">Brak obrazka w folderze obrazy/</div>`;

      const rows = rec.emotions.map(e =>
        `<tr><td>${{e.emotion}}</td><td>M = ${{e.mean.toFixed(2)}}, SD = ${{e.sd.toFixed(2)}}</td></tr>`
      ).join("");

      document.getElementById("details").innerHTML = `
        <div style="margin-top:8px;"><strong>Bodziec:</strong> ${{rec.film}} (<em>${{rec.dominant}}</em>)</div>
        ${{imgHtml}}
        <div class="stat-grid">
          <div><strong>MDS 1:</strong> ${{rec.mds1}}</div>
          <div><strong>MDS 2:</strong> ${{rec.mds2}}</div>
          <div><strong>Śr. (9 emocji):</strong> ${{rec.mean_all}}</div>
          <div><strong>SD (9 emocji):</strong> ${{rec.sd_all}}</div>
          <div style="grid-column: span 2;"><strong>Maks. średnia emocji:</strong> ${{rec.max_m}}</div>
        </div>
        <table class="em-table">
          <thead><tr><th>Emocja</th><th>Statystyki</th></tr></thead>
          <tbody>${{rows}}</tbody>
        </table>
      `;
    }}

    if (data.length > 0) {{
      renderInspector(data[0]);
    }}

    document.addEventListener("DOMContentLoaded", function() {{
      const plotDiv = document.querySelector(".plotly-graph-div");
      if (plotDiv) {{
        plotDiv.on("plotly_hover", function(ev) {{
          if (ev.points && ev.points.length > 0) {{
            const idx = ev.points[0].customdata;
            if (typeof idx === "number" && data[idx]) {{
              renderInspector(data[idx]);
            }}
          }}
        }});
        plotDiv.on("plotly_click", function(ev) {{
          if (ev.points && ev.points.length > 0) {{
            const idx = ev.points[0].customdata;
            if (typeof idx === "number" && data[idx]) {{
              renderInspector(data[idx]);
            }}
          }}
        }});
      }}
    }});
  </script>
</body>
</html>
"""

with open("mapa_mds.html", "w", encoding="utf-8") as f:
    f.write(html_page)

print("Zapisano poprawiony plik mapa_mds.html")
