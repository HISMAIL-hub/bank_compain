# app.py
import io, joblib, pandas as pd, streamlit as st
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from bank_compaign.transformers import EducationImputer, prepare

bundle = joblib.load("src/bank_compaign/model.joblib")
model, cols = bundle["model"], bundle["cols"]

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
HEADERS = ["client_id"] + REQUIRED

def score(raw):
    return model.predict_proba(prepare(raw[REQUIRED], cols))[:, 1]

def make_template():
    wb = Workbook(); ws = wb.active; ws.append(HEADERS)
    for c, opts in VALID.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"',
                            allow_blank=(c == "education"))
        ws.add_data_validation(dv)
        col = chr(ord("A") + HEADERS.index(c))
        dv.add(f"{col}2:{col}1000")
    buf = io.BytesIO(); wb.save(buf); return buf.getvalue()

def to_excel(df):
    buf = io.BytesIO(); df.to_excel(buf, index=False); return buf.getvalue()

st.title("Probabilité de souscription")
tab_file, tab_one = st.tabs(["Fichier Excel", "Client unique"])

with tab_file:
    st.download_button("Télécharger le modèle Excel", make_template(), "modele_clients.xlsx")
    file = st.file_uploader("Charger le fichier rempli", type="xlsx")
    if file:
        raw = pd.read_excel(file)
        missing = [c for c in REQUIRED if c not in raw.columns]
        if missing:
            st.error(f"Colonnes manquantes: {missing}"); st.stop()
        for c, ok in VALID.items():
            bad = raw.loc[~raw[c].isin(ok) & raw[c].notna(), c].unique()
            if len(bad):
                st.error(f"Valeurs inconnues dans '{c}': {list(bad)}"); st.stop()
        empty = [c for c in REQUIRED if c != "education" and raw[c].isna().any()]
        if empty:
            st.error(f"Cases vides dans: {empty}"); st.stop()

        out = raw.assign(probabilite=score(raw).round(3)).sort_values(
            "probabilite", ascending=False)
        out.insert(0, "rang", range(1, len(out) + 1))
        st.write(f"{len(out)} clients scorés")
        st.dataframe(out, use_container_width=True)
        st.download_button("Télécharger le classement (Excel)",
                           to_excel(out), "classement.xlsx")

with tab_one:
    with st.form("client"):
        c1, c2 = st.columns(2)
        age = c1.number_input("Âge", 18, 100, 40)
        balance = c2.number_input("Solde (balance)", value=0)
        job = c1.selectbox("Métier", VALID["job"])
        marital = c2.selectbox("Statut marital", VALID["marital"])
        education = c1.selectbox("Éducation", ["(inconnue)"] + VALID["education"])
        default = c2.selectbox("Défaut de crédit", VALID["default"], index=1)
        housing = c1.selectbox("Prêt immobilier", VALID["housing"], index=1)
        loan = c2.selectbox("Prêt personnel", VALID["loan"], index=1)
        contact = c1.selectbox("Contact", VALID["contact"])
        pdays = c2.number_input("Jours depuis le dernier contact (-1 : jamais contacté)", -1, 1000, -1)
        previous = c1.number_input("Contacts précédents", 0, 100, 0)
        poutcome = c2.selectbox("Résultat campagne précédente", VALID["poutcome"])
        go = st.form_submit_button("Calculer")

    if go:
        one = pd.DataFrame([{
            "age": age, "job": job, "marital": marital,
            "education": None if education == "(inconnue)" else education,
            "default": default, "balance": balance, "housing": housing,
            "loan": loan, "contact": contact, "pdays": pdays,
            "previous": previous, "poutcome": poutcome}])
        p = float(score(one)[0])
        st.metric("Probabilité de souscription", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
