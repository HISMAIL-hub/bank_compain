from pathlib import Path
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

from bank_compaign.transformers import EducationImputer, prepare  # noqa: F401

st.set_page_config(page_title="Objectif de collecte DAT", page_icon="📞", layout="wide")

MODEL_PATH = Path(__file__).parent / "model.joblib"
TAUX_DAT = 0.105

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

CLASSEMENTS = {
    "Collecte attendue (10,5 % du solde)": "collecte_attendue",
    "Collecte pondérée par la probabilité": "collecte_ponderee",
    "Probabilité de souscription": "probabilite",
}


@st.cache_resource
def load_bundle():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["cols"]


def score(raw, model, cols):
    return model.predict_proba(prepare(raw[REQUIRED], cols))[:, 1]


def predict(raw, model, cols):
    return model.predict(prepare(raw[REQUIRED], cols)).astype(bool)


def validate(raw):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        return [f"Colonnes manquantes : {missing}"]
    errors = []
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


def plan_campagne(scored, objectif, cout_appel, cle):
    """Souscripteurs prédits, classés selon `cle` ; garde les premiers jusqu'à atteindre l'objectif net."""
    cand = scored[scored["souscrit"]].copy()
    cand["collecte_attendue"] = TAUX_DAT * cand["balance"].clip(lower=0)
    cand["collecte_ponderee"] = cand["collecte_attendue"] * cand["probabilite"]
    cand = cand.sort_values(cle, ascending=False).reset_index(drop=True)
    cand["rang"] = np.arange(1, len(cand) + 1)
    cand["collecte_cumulee"] = cand["collecte_attendue"].cumsum()
    cand["cout_cumule"] = cand["rang"] * cout_appel
    cand["net_cumule"] = cand["collecte_cumulee"] - cand["cout_cumule"]
    atteint = cand.index[cand["net_cumule"] >= objectif]
    k = int(atteint[0]) + 1 if len(atteint) else None
    return cand, k


try:
    model, cols = load_bundle()
except Exception as exc:
    st.error(f"Impossible de charger le modèle ({MODEL_PATH.name}) : {exc}")
    st.stop()

with st.sidebar:
    st.header("Paramètres de campagne")
    objectif = st.number_input("Objectif de collecte net (€)", 0.0, 1e9, 100000.0, step=5000.0,
                               help="Argent déposé − coûts de campagne")
    cout_appel = st.number_input("Coût unitaire d'un appel (€)", 0.0, 1000.0, 5.0, step=0.5)
    st.caption(f"Taux de placement en DAT : {TAUX_DAT:.1%} du solde du client.")
    classement = st.radio("Classement des clients à appeler", list(CLASSEMENTS))
    st.caption("La collecte pondérée vaut 10,5 % du solde multiplié par la probabilité de souscription. "
               "Elle ne sert qu'à ordonner les appels : l'objectif net reste calculé sur la collecte attendue.")

st.title("📞 Objectif de collecte DAT")
tab_file, tab_one = st.tabs(["Table de clients", "Client unique"])

with tab_file:
    c_a, c_b = st.columns([1, 2])
    c_a.download_button("Télécharger le modèle Excel", make_template(), "modele_clients.xlsx")
    file = c_b.file_uploader("Charger la table des clients", type="xlsx")

    if file:
        raw = pd.read_excel(file)
        errors = validate(raw)
        if errors:
            for e in errors:
                st.error(e)
            st.stop()

        scored = raw.copy()
        scored["probabilite"] = score(raw, model, cols)
        scored["souscrit"] = predict(raw, model, cols)

        st.subheader(f"1. Clients estimés souscripteurs ({int(scored['souscrit'].sum())} sur {len(scored)})")
        souscripteurs = scored[scored["souscrit"]].drop(columns=["souscrit"])
        st.dataframe(souscripteurs, use_container_width=True, hide_index=True)
        st.download_button("Télécharger les souscripteurs estimés", to_excel(souscripteurs),
                           "souscripteurs_estimes.xlsx")

        cand, k = plan_campagne(scored, objectif, cout_appel, CLASSEMENTS[classement])
        st.subheader("2. Clients à appeler pour atteindre l'objectif")
        if cand.empty:
            st.warning("Aucun client n'est estimé souscripteur.")
        else:
            max_net = float(cand["net_cumule"].max())
            if k is None:
                st.error(f"Objectif inatteignable avec cette table : le net maximal est de "
                         f"{max_net:,.0f} €. Tous les souscripteurs estimés sont affichés.".replace(",", " "))
                k_show = int(cand["net_cumule"].idxmax()) + 1
            else:
                k_show = k
            appeles = cand.head(k_show)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Clients à appeler", k_show)
            m2.metric("Collecte attendue", f"{appeles['collecte_attendue'].sum():,.0f} €".replace(",", " "))
            m3.metric("Coût de campagne", f"{k_show * cout_appel:,.0f} €".replace(",", " "))
            m4.metric("Net (objectif : {:,.0f} €)".format(objectif).replace(",", " "),
                      f"{appeles['net_cumule'].iloc[-1]:,.0f} €".replace(",", " "))
            st.caption(f"Collecte pondérée par la probabilité sur ces clients : "
                       f"{appeles['collecte_ponderee'].sum():,.0f} €".replace(",", " "))
            a_appeler = appeles.drop(columns=["souscrit", "collecte_cumulee", "cout_cumule", "net_cumule"],
                                     errors="ignore")
            st.dataframe(a_appeler, use_container_width=True, hide_index=True)
            st.download_button("Télécharger les clients à appeler", to_excel(a_appeler),
                               "clients_a_appeler.xlsx")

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
        client = pd.DataFrame([{
            "age": age, "job": job, "marital": marital,
            "education": None if education == "(inconnue)" else education,
            "default": default, "balance": balance, "housing": housing, "loan": loan,
            "contact": contact, "pdays": pdays, "previous": previous, "poutcome": poutcome}])
        p = float(score(client, model, cols)[0])
        souscrit = bool(predict(client, model, cols)[0])
        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilité de souscription", f"{p:.1%}")
        r2.metric("Estimation du modèle", "Souscrira" if souscrit else "Ne souscrira pas")
        r3.metric("Collecte attendue si souscription", f"{TAUX_DAT * max(balance, 0):,.0f} €".replace(",", " "))
        st.progress(min(max(p, 0.0), 1.0))
