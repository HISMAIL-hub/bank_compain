from pathlib import Path
import io

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

from bank_compaign.transformers import EducationImputer, prepare  # noqa: F401 (requis pour charger le modèle)

st.set_page_config(page_title="Ciblage campagne dépôt", page_icon="📞", layout="wide")

MODEL_PATH = Path(__file__).parent / "model.joblib"

REQUIRED = ["age", "job", "marital", "education", "default", "balance",
            "housing", "loan", "contact", "pdays", "previous", "poutcome"]
VALID = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
            "retired", "self-employed", "services", "student", "technician",
            "unemployed", "unknown"],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary"],
    "default": ["yes", "no"], "housing": ["yes", "no"], "loan": ["yes", "no"],
    "contact": ["cellular", "telephone", "unknown"],
    "poutcome": ["unknown", "failure", "success", "other"],
}
RANGES = {"age": (18, 100), "balance": (-10000, 200000),
          "pdays": (-1, 1000), "previous": (0, 100)}
HEADERS = ["client_id"] + REQUIRED
WHAT_IF = ["contact", "poutcome", "housing", "loan", "marital", "education", "default"]


@st.cache_resource
def load_bundle():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["cols"]


def score(raw, model, cols):
    return model.predict_proba(prepare(raw[REQUIRED], cols))[:, 1]


def segment(p, high, low):
    return "Prioritaire" if p >= high else ("À considérer" if p >= low else "Faible")


def validate(raw):
    errors = []
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        return [f"Colonnes manquantes : {missing}"]
    for c, ok in VALID.items():
        bad = raw.loc[~raw[c].isin(ok) & raw[c].notna(), c].unique()
        if len(bad):
            errors.append(f"Valeurs inconnues dans « {c} » : {list(bad)}")
    empty = [c for c in REQUIRED if c != "education" and raw[c].isna().any()]
    if empty:
        errors.append(f"Cases vides dans : {empty}")
    for c, (lo, hi) in RANGES.items():
        num = pd.to_numeric(raw[c], errors="coerce")
        n_bad = int((num.isna() | (num < lo) | (num > hi)).sum())
        if n_bad:
            errors.append(f"« {c} » : {n_bad} valeur(s) non numérique(s) ou hors de [{lo} ; {hi}]")
    return errors


def make_template():
    wb = Workbook()
    ws = wb.active
    ws.append(HEADERS)
    for c, opts in VALID.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"',
                            allow_blank=(c == "education"))
        ws.add_data_validation(dv)
        col = chr(ord("A") + HEADERS.index(c))
        dv.add(f"{col}2:{col}5000")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def to_excel(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


try:
    model, cols = load_bundle()
except Exception as exc:  # modèle absent ou incompatible
    st.error(f"Impossible de charger le modèle ({MODEL_PATH.name}) : {exc}")
    st.stop()

# ---------- Barre latérale : budget et hypothèses ----------
with st.sidebar:
    st.header("Campagne")
    budget = st.number_input("Budget d'appels", 1, 100000, 1000, step=100)
    st.subheader("Hypothèses économiques")
    st.caption("Valeurs d'exemple à remplacer par les vraies données de la banque.")
    cost_call = st.number_input("Coût d'un appel (€)", 0.0, 1000.0, 5.0, step=0.5)
    st.subheader("Segments")
    high = st.slider("Seuil « Prioritaire »", 0.0, 1.0, 0.70, 0.05)
    low = st.slider("Seuil « À considérer »", 0.0, 1.0, 0.40, 0.05)

st.title("📞 Ciblage de la campagne de dépôt à terme")
st.caption("Les clients sont classés par probabilité de souscription. Le classement est plus fiable "
           "que le pourcentage affiché, dont la calibration n'est pas vérifiée.")

tab_file, tab_one, tab_model = st.tabs(["Fichier clients", "Client unique", "À propos du modèle"])

# ---------- Onglet 1 : fichier ----------
with tab_file:
    c_a, c_b = st.columns([1, 2])
    c_a.download_button("Télécharger le modèle Excel", make_template(), "modele_clients.xlsx")
    file = c_b.file_uploader("Charger le fichier rempli", type="xlsx")

    o1, o2, o3 = st.columns(3)
    objective = o1.number_input(
        "Objectif de collecte nette (€)", 0.0, 1e9, 50000.0, step=1000.0,
        help="Collecte attendue moins coût de campagne, à atteindre.")
    placement_rate = o2.number_input(
        "Part du solde placée en DAT (%)", 0.0, 100.0, 10.5, step=0.5) / 100
    rank_by = o3.radio("Classer les clients par",
                       ["Probabilité", "Collecte attendue"], horizontal=True)

    if file:
        raw = pd.read_excel(file)
        errors = validate(raw)
        if errors:
            for e in errors:
                st.error(e)
            st.stop()

        out = raw.copy()
        out["probabilite"] = score(out, model, cols)
        out["collecte_si_souscrit"] = placement_rate * out["balance"].clip(lower=0)
        out["collecte_attendue"] = out["probabilite"] * out["collecte_si_souscrit"]
        sort_col = "probabilite" if rank_by == "Probabilité" else "collecte_attendue"
        out = out.sort_values(sort_col, ascending=False).reset_index(drop=True)
        out.insert(0, "rang", np.arange(1, len(out) + 1))
        out["segment"] = out["probabilite"].apply(lambda p: segment(p, high, low))

        k = int(min(budget, len(out)))
        out["a_appeler"] = out["rang"] <= k
        cum = out["probabilite"].cumsum()
        exp_k = float(cum.iloc[k - 1])
        random_k = float(out["probabilite"].mean() * k)

        collect_k = float(out["collecte_attendue"].cumsum().iloc[k - 1])
        cost_k = k * cost_call
        profit = out["collecte_attendue"].cumsum() - out["rang"] * cost_call
        profit_k = float(profit.iloc[k - 1])
        k_opt = int(profit.idxmax()) + 1
        reached = profit[profit >= objective]
        k_reach = int(reached.index[0]) + 1 if len(reached) else None

        fmt = lambda x: f"{x:,.0f} €".replace(",", " ")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clients scorés", f"{len(out):,}".replace(",", " "))
        m2.metric(f"Souscriptions attendues ({k} appels)", f"{exp_k:.0f}",
                  f"{exp_k - random_k:+.0f} vs hasard")
        m3.metric("Collecte attendue", fmt(collect_k))
        m4.metric("Coût de campagne", fmt(cost_k))
        m5.metric("Profit attendu", fmt(profit_k),
                  f"{profit_k - objective:+,.0f} € vs objectif".replace(",", " "))

        if objective > 0:
            st.progress(min(max(profit_k / objective, 0.0), 1.0))
        if profit_k >= objective:
            st.success(f"Objectif atteint : profit attendu {fmt(profit_k)} "
                       f"pour un objectif de {fmt(objective)}.")
        elif k_reach is not None:
            st.warning(f"Objectif non atteint avec {k} appels (manque {fmt(objective - profit_k)}). "
                       f"Il serait atteint à partir de {k_reach} appels.")
        else:
            st.error(f"Objectif inatteignable avec ce fichier : le profit maximal est "
                     f"{fmt(profit.max())}, obtenu avec {k_opt} appels.")
        st.info(f"Le nombre d'appels qui maximise le profit est d'environ **{k_opt}**. "
                "Ces estimations s'appuient sur les probabilités du modèle.")

        left, right = st.columns(2)
        curve = pd.DataFrame({
            "rang": out["rang"],
            "Modèle": cum,
            "Hasard": out["rang"] * out["probabilite"].mean(),
        }).melt("rang", var_name="stratégie", value_name="souscriptions attendues")
        chart = alt.Chart(curve).mark_line().encode(
            x=alt.X("rang:Q", title="Clients appelés"),
            y=alt.Y("souscriptions attendues:Q", title="Souscriptions attendues"),
            color="stratégie:N")
        rule = alt.Chart(pd.DataFrame({"rang": [k]})).mark_rule(strokeDash=[4, 4]).encode(x="rang:Q")
        left.subheader("Gain cumulé")
        left.altair_chart(chart + rule, use_container_width=True)

        hist = alt.Chart(out).mark_bar().encode(
            x=alt.X("probabilite:Q", bin=alt.Bin(maxbins=20), title="Probabilité"),
            y=alt.Y("count():Q", title="Clients"))
        right.subheader("Répartition des probabilités")
        right.altair_chart(hist, use_container_width=True)

        st.subheader("Classement")
        f1, f2 = st.columns(2)
        seg_sel = f1.multiselect("Segments", ["Prioritaire", "À considérer", "Faible"],
                                 default=["Prioritaire", "À considérer", "Faible"])
        job_sel = f2.multiselect("Métiers", sorted(out["job"].unique()))
        view = out[out["segment"].isin(seg_sel)]
        if job_sel:
            view = view[view["job"].isin(job_sel)]
        st.dataframe(
            view, use_container_width=True, hide_index=True,
            column_config={"probabilite": st.column_config.ProgressColumn(
                "probabilite", min_value=0.0, max_value=1.0, format="%.2f")})
        d1, d2 = st.columns(2)
        d1.download_button("Télécharger le classement complet", to_excel(out), "classement.xlsx")
        d2.download_button(f"Télécharger la liste d'appels ({k})",
                           to_excel(out[out["a_appeler"]]), "liste_appels.xlsx")

# ---------- Onglet 2 : client unique ----------
with tab_one:
    with st.form("client"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Âge", 18, 100, 40)
        balance = c2.number_input("Solde (balance)", -10000, 200000, 0)
        education = c3.selectbox("Éducation", ["(inconnue)"] + VALID["education"])
        job = c1.selectbox("Métier", VALID["job"])
        marital = c2.selectbox("Statut marital", VALID["marital"])
        contact = c3.selectbox("Contact", VALID["contact"])
        default = c1.selectbox("Défaut de crédit", VALID["default"], index=1)
        housing = c2.selectbox("Prêt immobilier", VALID["housing"], index=1)
        loan = c3.selectbox("Prêt personnel", VALID["loan"], index=1)
        pdays = c1.number_input("Jours depuis le dernier contact (-1 : jamais contacté)", -1, 1000, -1)
        previous = c2.number_input("Contacts précédents", 0, 100, 0)
        poutcome = c3.selectbox("Résultat campagne précédente", VALID["poutcome"])
        go = st.form_submit_button("Calculer")

    if go:
        client = {"age": age, "job": job, "marital": marital,
                  "education": None if education == "(inconnue)" else education,
                  "default": default, "balance": balance, "housing": housing,
                  "loan": loan, "contact": contact, "pdays": pdays,
                  "previous": previous, "poutcome": poutcome}
        p = float(score(pd.DataFrame([client]), model, cols)[0])
        r1, r2 = st.columns([1, 2])
        r1.metric("Probabilité de souscription", f"{p:.1%}")
        r1.markdown(f"Segment : **{segment(p, high, low)}**")
        r1.progress(min(max(p, 0.0), 1.0))

        rows = []
        for var in WHAT_IF:
            for opt in VALID[var]:
                if opt == client[var]:
                    continue
                alt_client = {**client, var: opt}
                p_alt = float(score(pd.DataFrame([alt_client]), model, cols)[0])
                rows.append({"variable": var, "si la valeur était": opt,
                             "probabilité": p_alt, "écart": p_alt - p})
        wi = pd.DataFrame(rows)
        wi = wi.reindex(wi["écart"].abs().sort_values(ascending=False).index).head(8)
        r2.subheader("Et si une caractéristique changeait ?")
        r2.dataframe(
            wi.assign(probabilité=(wi["probabilité"] * 100).round(1),
                      écart=(wi["écart"] * 100).round(1)).rename(
                columns={"probabilité": "probabilité (%)", "écart": "écart (points)"}),
            hide_index=True, use_container_width=True)
        r2.caption("Chaque ligne modifie une seule caractéristique et laisse les autres inchangées. "
                   "Ce sont des corrélations observées, pas des effets causaux.")

# ---------- Onglet 3 : modèle ----------
with tab_model:
    st.subheader("Variables utilisées par le modèle")
    st.write(f"{len(cols)} colonnes après préparation :")
    st.code(", ".join(cols))
    st.subheader("Variables exclues")
    st.markdown(
        "- `duration` : connue seulement après l'appel.\n"
        "- `campaign` : compte aussi l'appel en cours.\n"
        "- `day`, `month` : non retenues.")
    for forbidden in ("duration", "campaign"):
        if forbidden in cols:
            st.warning(f"Le modèle chargé contient « {forbidden} » : fichier `model.joblib` obsolète, "
                       "à régénérer avec `modeling.ipynb`.")
    st.subheader("Limites")
    st.markdown(
        "- Les probabilités ne sont pas vérifiées en calibration : le classement est plus fiable que le pourcentage.\n"
        "- Le jeu d'entraînement contient environ 47 % de souscripteurs, bien plus qu'une campagne réelle.\n"
        "- La collecte attendue = probabilité × part du solde placée en DAT × solde (solde négatif compté à 0).\n"
        "- Les hypothèses économiques et l'objectif sont des exemples.")
