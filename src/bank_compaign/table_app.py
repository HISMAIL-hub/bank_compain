from pathlib import Path
import io

import joblib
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


def predict(raw, model, cols):
    return model.predict(prepare(raw[REQUIRED], cols))


def score(raw, model, cols):
    return model.predict_proba(prepare(raw[REQUIRED], cols))[:, 1]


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

# ---------- Barre latérale : campagne et hypothèses ----------
with st.sidebar:
    st.header("Campagne")
    max_calls = st.number_input("Nombre maximal de clients à appeler", 1, 1000000, 1000, step=100,
                                help="Limite l'appel aux clients qui ont la plus forte collecte "
                                     "parmi ceux que le modèle prédit souscripteurs.")
    st.caption("Valeur d'exemple à remplacer par la vraie donnée de la banque.")
    cost_call = st.number_input("Coût d'un appel (€)", 0.0, 1000.0, 5.0, step=0.5)

st.title("📞 Ciblage de la campagne de dépôt à terme")
st.caption("Le modèle indique quels clients vont souscrire. Ces clients sont appelés (dans la limite "
           "fixée) et la collecte attendue est comparée à l'objectif.")

tab_file, tab_one, tab_model = st.tabs(["Fichier clients", "Client unique", "À propos du modèle"])

# ---------- Onglet 1 : fichier ----------
with tab_file:
    c_a, c_b = st.columns([1, 2])
    c_a.download_button("Télécharger le modèle Excel", make_template(), "modele_clients.xlsx")
    file = c_b.file_uploader("Charger le fichier rempli", type="xlsx")

    o1, o2 = st.columns(2)
    objective = o1.number_input(
        "Objectif de collecte nette (€)", 0.0, 1e9, 50000.0, step=1000.0,
        help="Collecte attendue moins coût de campagne, à atteindre.")
    placement_rate = o2.number_input(
        "Part du solde placée en DAT (%)", 0.0, 100.0, 10.5, step=0.5) / 100

    if file:
        raw = pd.read_excel(file)
        errors = validate(raw)
        if errors:
            for e in errors:
                st.error(e)
            st.stop()

        will_subscribe = predict(raw, model, cols).astype(bool)
        predicted = raw[will_subscribe].copy()
        predicted["collecte"] = placement_rate * predicted["balance"].clip(lower=0)
        predicted = predicted.sort_values("collecte", ascending=False).reset_index(drop=True)
        n_predicted = len(predicted)
        called = predicted.head(int(max_calls))

        n_called = len(called)
        collect = float(called["collecte"].sum())
        cost = n_called * cost_call
        profit = collect - cost

        fmt = lambda x: f"{x:,.0f} €".replace(",", " ")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clients analysés", f"{len(raw):,}".replace(",", " "))
        m2.metric("Clients à appeler", f"{n_called:,}".replace(",", " "),
                  f"sur {n_predicted:,} prédits souscripteurs".replace(",", " "), delta_color="off")
        m3.metric("Collecte", fmt(collect))
        m4.metric("Coût de campagne", fmt(cost))
        m5.metric("Profit", fmt(profit),
                  f"{profit - objective:+,.0f} € vs objectif".replace(",", " "))

        if objective > 0:
            st.progress(min(max(profit / objective, 0.0), 1.0))
        if profit >= objective:
            st.success(f"Objectif atteint : profit estimé {fmt(profit)} "
                       f"pour un objectif de {fmt(objective)}.")
        else:
            st.warning(f"Objectif non atteint : profit estimé {fmt(profit)} "
                       f"pour un objectif de {fmt(objective)} (manque {fmt(objective - profit)}).")
        if n_predicted > n_called:
            st.info(f"{n_predicted - n_called} client(s) prédits souscripteurs ne sont pas appelés "
                    "à cause de la limite fixée dans la barre latérale.")

        st.subheader("Clients à appeler")
        job_sel = st.multiselect("Métiers", sorted(called["job"].unique()) if n_called else [])
        view = called[called["job"].isin(job_sel)] if job_sel else called
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button(f"Télécharger la liste d'appels ({n_called})",
                           to_excel(called), "liste_appels.xlsx")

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
        will_subscribe_one = bool(predict(pd.DataFrame([client]), model, cols)[0])
        r1, r2 = st.columns([1, 2])
        r1.metric("Prédiction du modèle", "Va souscrire" if will_subscribe_one else "Ne va pas souscrire")
        r1.metric("Probabilité de souscription", f"{p:.1%}")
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
        "- La prédiction oui/non est celle du modèle (`predict`) ; elle n'est pas parfaite : certains clients "
        "appelés ne souscriront pas et certains souscripteurs ne seront pas détectés.\n"
        "- Le jeu d'entraînement contient environ 47 % de souscripteurs, bien plus qu'une campagne réelle : "
        "le nombre de clients à appeler peut être surestimé.\n"
        "- Collecte = part du solde placée en DAT × solde des clients prédits souscripteurs appelés "
        "(solde négatif compté à 0).\n"
        "- Si la limite d'appels est inférieure au nombre de souscripteurs prédits, on appelle ceux "
        "qui ont la plus forte collecte.\n"
        "- Le coût d'appel et l'objectif sont des exemples.")
