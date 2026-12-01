"""SDSS17 Astronomical Object Classification - interactive Streamlit app.

Run the pipeline first (./run_notebooks.sh executes notebooks 01 -> 05 and writes
artifacts/), then:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import CLASSES, FEATURE_SETS, add_color_indices, MAGS  # noqa: E402

ART = ROOT / "artifacts"
EDA, EM, CMP, MODELS = ART / "eda", ART / "emeans", ART / "comparison", ART / "models"
COLOR_MAP = {"GALAXY": "#4c78a8", "QSO": "#e45756", "STAR": "#f2b134"}

st.set_page_config(page_title="SDSS17 Object Classifier", page_icon="🔭", layout="wide")


# ------------------------------------------------------------------ loading helpers
def ready() -> bool:
    return (ART / "final_model.json").exists()


@st.cache_data
def read_json(p):
    return json.loads(Path(p).read_text())


@st.cache_data
def read_csv(p):
    return pd.read_csv(p)


@st.cache_resource
def load_model(cfg: str, name: str):
    if name == "catboost":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(); m.load_model(str(MODELS / f"{cfg}_catboost.cbm")); return m
    return joblib.load(MODELS / f"{cfg}_lightgbm.joblib")


@st.cache_resource
def load_emeans():
    return joblib.load(EM / "scaler_with_redshift.joblib"), np.load(EM / "centroids_with_redshift.npy")


def predict_proba(cfg, name, X):
    return np.asarray(load_model(cfg, name).predict_proba(X[FEATURE_SETS[cfg]]))


def nearest_cluster(X):
    sc, C = load_emeans()
    Z = sc.transform(X[FEATURE_SETS["with_redshift"]]).astype("float32")
    d = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def img(path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Missing figure: {Path(path).name}")


# ------------------------------------------------------------------ pages
def page_overview(final):
    st.title("🔭 SDSS17 Astronomical Object Classification")
    st.caption("Classify SDSS objects as GALAXY, QSO (quasar) or STAR from photometry and redshift - "
               "E-Means clustering, CatBoost and LightGBM tuned with Optuna, tracked with MLflow.")
    ov = read_json(EDA / "overview.json")
    t = final["test"]
    c = st.columns(5)
    c[0].metric("Final model", final["model"].title())
    c[1].metric("Test Macro-F1", f"{t['macro_f1']:.4f}")
    c[2].metric("Test accuracy", f"{t['accuracy']:.4f}")
    c[3].metric("Rows used", f"{ov['rows_after_cleaning']:,}")
    c[4].metric("Features", len(final["features"]))
    st.subheader("Pipeline")
    st.markdown(
        f"""
1. **Data & EDA** - {ov['shape'][0]:,} rows, {ov['shape'][1]} columns, no missing values, no duplicate rows;
   {ov['rows_removed_by_cleaning']} row removed for the `-9999` "no measurement" sentinel in `u/g/z`.
2. **Features** - magnitudes `u g r i z`, colour indices `u-g g-r r-i i-z`, and `redshift` (ablation without it).
   Identifier and metadata columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID`) and sky position (`alpha`, `delta`) are excluded.
3. **Split** - stratified 70/15/15 train/validation/test; scalers are fit on train only.
4. **E-Means** (official Faiss `faiss.contrib.e_means`) with k = 3, evaluated by Silhouette, Davies-Bouldin, ARI, NMI.
5. **CatBoost & LightGBM** - each tuned independently with Optuna (objective: validation Macro-F1); the winner is selected on validation Macro-F1 and evaluated once on the untouched test set.
6. **MLflow** - parameters, metrics, Optuna trials (nested runs), confusion matrices, timings, and model artifacts; the selected model is registered.
"""
    )
    st.subheader("Class distribution")
    cc = pd.Series(ov["class_counts"]).reindex(CLASSES)
    fig = px.bar(x=cc.index, y=cc.values, color=cc.index, color_discrete_map=COLOR_MAP,
                 labels={"x": "class", "y": "objects"}, text=[f"{v:,}" for v in cc.values])
    fig.update_layout(showlegend=False, height=330)
    st.plotly_chart(fig, width="stretch")


def page_models(final):
    st.title("CatBoost vs LightGBM")
    mt = read_csv(CMP / "metrics_all.csv"); tune = read_csv(CMP / "tuning_summary.csv")
    st.success(f"Final model: **{final['model'].title()}** (highest validation Macro-F1 among the Optuna-tuned models, "
               "with redshift; the test set was reported once, after selection).")
    for line in final["explanation"]:
        st.markdown(f"- {line}")
    tabs = st.tabs(["Test metrics", "Confusion matrices", "Optuna", "Redshift impact", "Feature importance"])
    cfg_names = {"with_redshift": "with redshift", "without_redshift": "without redshift"}
    with tabs[0]:
        cfg = st.radio("Feature configuration", list(cfg_names), format_func=cfg_names.get, horizontal=True)
        split = st.radio("Split", ["test", "val"], horizontal=True)
        t = mt[(mt.config == cfg) & (mt.split == split)].drop(columns=["config", "split"]).set_index("model")
        st.dataframe(t.style.format("{:.4f}").highlight_max(axis=0, color="#cfe8cf"), width="stretch")
        if cfg == "with_redshift" and split == "test":
            img(CMP / "metrics_comparison.png")
        long = t[["accuracy", "macro_f1", "weighted_f1", "precision_macro", "recall_macro"]].reset_index().melt("model")
        st.plotly_chart(px.bar(long, x="variable", y="value", color="model", barmode="group", height=360)
                        .update_yaxes(range=[max(0, long.value.min() - 0.02), 1]), width="stretch")
    with tabs[1]:
        cfg = st.radio("Configuration", list(cfg_names), format_func=cfg_names.get, horizontal=True, key="cmcfg")
        c = st.columns(2)
        for col, name in zip(c, ["catboost", "lightgbm"]):
            with col:
                st.markdown(f"**{name.title()}**"); img(CMP / f"{cfg}_{name}" / "confusion_matrix_test.png")
                r = read_json(CMP / f"{cfg}_{name}" / "result.json")
                st.dataframe(pd.DataFrame(r["classification_report_test"]).T.round(4), width="stretch")
    with tabs[2]:
        st.dataframe(tune.set_index(["config", "model"]).T, width="stretch")
        cfg = st.radio("Study", list(cfg_names), format_func=cfg_names.get, horizontal=True, key="optcfg")
        c = st.columns(2)
        for col, name in zip(c, ["catboost", "lightgbm"]):
            with col:
                st.markdown(f"**{name.title()}**"); d = CMP / f"{cfg}_{name}"
                img(d / "optuna_history.png")
                if (d / "optuna_param_importance.png").exists(): img(d / "optuna_param_importance.png")
                with st.expander("All trials"):
                    st.dataframe(read_csv(d / "optuna_trials.csv"), width="stretch")
        st.caption("Optuna objective: validation Macro-F1. The test set was never used during optimisation.")
    with tabs[3]:
        img(CMP / "redshift_impact.png")
        z = mt[mt.split == "test"].pivot(index="model", columns="config", values="macro_f1")
        z["drop when removing redshift"] = z["with_redshift"] - z["without_redshift"]
        st.dataframe(z.style.format("{:.4f}"), width="stretch")
        st.dataframe(read_csv(CMP / "per_class_f1.csv").round(4), width="stretch")
        st.caption("Without redshift only photometry remains; QSOs and galaxies overlap strongly in colour, so the QSO and STAR F1 scores drop the most.")
    with tabs[4]:
        c = st.columns(2)
        for col, name in zip(c, ["catboost", "lightgbm"]):
            with col:
                st.markdown(f"**{name.title()}**"); img(CMP / f"with_redshift_{name}" / "feature_importance.png")


def page_predict(final):
    st.title("Predict an object's class")
    use_z = st.toggle("Use redshift (recommended)", value=True,
                      help="Turn off to use the photometry-only model (much less accurate).")
    cfg = "with_redshift" if use_z else "without_redshift"
    default = final["model"] if use_z else final["photometry_only_best"]
    choice = st.selectbox("Model", ["catboost", "lightgbm"], index=["catboost", "lightgbm"].index(default),
                          format_func=lambda n: n.title() + ("  (selected final model)" if n == default else ""))
    tab1, tab2 = st.tabs(["Single object", "Batch (CSV)"])
    sample = read_csv(ART / "data_sample.csv")
    with tab1:
        if "vals" not in st.session_state:
            st.session_state.vals = dict(u=22.0, g=21.0, r=20.5, i=20.2, z=20.0, redshift=0.4)
        c = st.columns(4)
        for cls, col in zip(CLASSES, c[:3]):
            if col.button(f"Random {cls} from data"):
                row = sample[sample["class"] == cls].sample(1).iloc[0]
                st.session_state.vals = {k: float(row[k]) for k in MAGS + ["redshift"]}
        v = st.session_state.vals
        a = st.columns(6); new = {}
        for col, k in zip(a, MAGS + ["redshift"]):
            new[k] = col.number_input(k, value=float(v[k]), format="%.4f", step=0.1 if k != "redshift" else 0.01,
                                      key=f"in_{k}_{hash(str(v))}")
        if any(not (10 < new[k] < 35) for k in MAGS):
            st.warning("Magnitudes outside 10-35 are unusual for SDSS photometry; results may be unreliable.")
        if new["redshift"] < -0.01:
            st.warning("Negative redshift is only physical as a small measurement error (nearby stars).")
        X = add_color_indices(pd.DataFrame([new]))
        p = predict_proba(cfg, choice, X)[0]
        pred = CLASSES[int(p.argmax())]
        m = st.columns(3)
        m[0].metric("Predicted class", pred); m[1].metric("Confidence", f"{p.max():.1%}")
        if use_z:
            m[2].metric("E-Means cluster (unsupervised)", f"cluster {int(nearest_cluster(X)[0])}")
        fig = go.Figure(go.Bar(x=CLASSES, y=p, marker_color=[COLOR_MAP[c] for c in CLASSES], text=[f"{x:.1%}" for x in p]))
        fig.update_layout(yaxis=dict(range=[0, 1], title="probability"), height=320, title="Class probabilities")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(X[FEATURE_SETS[cfg]].round(4), width="stretch")
        with st.expander("Compare both models on this object"):
            comp = pd.DataFrame({n.title(): predict_proba(cfg, n, X)[0] for n in ["catboost", "lightgbm"]}, index=CLASSES)
            st.dataframe(comp.style.format("{:.3f}"), width="stretch")
    with tab2:
        need = MAGS + (["redshift"] if use_z else [])
        st.write("Upload a CSV with columns:", ", ".join(f"`{n}`" for n in need), "(extra columns are kept, identifiers are ignored).")
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            df = pd.read_csv(up)
            missing = [c for c in need if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                bad = (df[MAGS] < -1000).any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} rows contain the -9999 sentinel and were skipped.")
                ok = df.loc[~bad].copy()
                if "redshift" not in ok: ok["redshift"] = 0.0
                X = add_color_indices(ok)
                P = predict_proba(cfg, choice, X)
                out = ok.copy(); out["predicted_class"] = [CLASSES[i] for i in P.argmax(1)]
                for i, c in enumerate(CLASSES): out[f"p_{c}"] = P[:, i].round(4)
                st.dataframe(out.head(500), width="stretch")
                st.plotly_chart(px.pie(out, names="predicted_class", color="predicted_class", color_discrete_map=COLOR_MAP,
                                       title="Predicted class mix"), width="stretch")
                if "class" in out.columns:
                    from sklearn.metrics import accuracy_score, f1_score
                    st.info(f"Labels found in file - accuracy {accuracy_score(out['class'], out['predicted_class']):.4f}, "
                            f"Macro-F1 {f1_score(out['class'], out['predicted_class'], average='macro'):.4f}")
                st.download_button("Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
        else:
            st.download_button("Download example CSV", sample.drop(columns="class").head(20).to_csv(index=False).encode(),
                               "example_input.csv", "text/csv")


# ------------------------------------------------------------------ main
if not ready():
    st.error("Artifacts not found. Run the pipeline first: `./run_notebooks.sh` "
             "(executes notebooks 01 -> 05 and writes `artifacts/`), then restart this app. "
             "The dataset must be at `data/star_classification.csv` (or `SDSS17_DATA` set) - see README.")
    st.stop()

final = read_json(ART / "final_model.json")
page = st.sidebar.radio("Navigate", ["Overview", "Model comparison", "Predict"])
st.sidebar.markdown("---")
st.sidebar.caption("Dataset: SDSS17 stellar classification (Kaggle: fedesoriano/stellar-classification-dataset-sdss17). "
                   "Models trained on 70% of the data; metrics on the untouched 15% test split.")
{"Overview": lambda: page_overview(final),
 "Model comparison": lambda: page_models(final),
 "Predict": lambda: page_predict(final)}[page]()
