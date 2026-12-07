"""Streamlit front end: who to contact, call them, does the model work, and did the calls pay off.

    streamlit run app/streamlit_app.py

Environment
    REPURCHASE_SOURCE    "synthetic" (default), "csv:<path>" or "module:function"
    REPURCHASE_CONTACTS  "module:function" returning customer_id, name, phone (demo: fake contacts)
    REPURCHASE_DB        SQLite file for campaigns and calls (default ~/.customer-repurchase/calls.db)
    REPURCHASE_CURRENCY  label for amounts (default "USD")
    APP_LANG             "en" | "es"
"""
from __future__ import annotations

import importlib
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from repurchase import sources
from repurchase.calls import (
    LABELS,
    OUTCOMES,
    CallStore,
    add_business_days,
    campaign_outcomes,
    demo_contacts,
    tel_url,
    whatsapp_url,
)
from repurchase.evaluation import backtest, calibration_table
from repurchase.experiment import assign_groups, evaluate, min_detectable_effect
from repurchase.explain import reasons
from repurchase.features import snapshot, snapshots
from repurchase.model import RepurchaseModel

T = {
    "en": dict(
        title="Customer repurchase", sub="Which existing customers will buy again in the next {h} days",
        data="Data", demo="Synthetic demo data — no real company", rows="{n:,} purchases · {c:,} customers · {a} to {b}",
        caller="Who is calling", tab_list="Who to contact", tab_calls="Calls", tab_work="Does it work?",
        tab_test="Contact test",
        cutoff="Score as of", top="List size", min_days="Leave out customers who bought in the last … days",
        only_phone="Only customers with a phone", p="P(buy)", amt="If it buys", ev="Expected value",
        why="Why", days="Days since last", n="Purchases", name="Customer", phone="Phone", dl="Download list (CSV)",
        expected="Expected buyers in the list: **{e:.0f}** of {n} · expected value **{cur} {v:,.0f}**",
        model_info="Model trained on cutoffs {a} to {b} · {n:,} rows · probabilities calibrated on {c}",
        new_camp="Turn this list into a call campaign", camp_name="Campaign name",
        control="Share left uncalled (control group)", create="Create campaign",
        mde="With {n} called and {c} not called, at a buy rate of {b:.1%}, the test can see a difference of "
            "**{m:.1%}** points or more.",
        created="Campaign #{id} created: {n} customers to call, {c} in control. Open the **Calls** tab.",
        no_camp="No campaigns yet. Create one from **Who to contact**.", camp="Campaign",
        prog="{done} of {tot} done · {due} due today · calls made: {calls} · reached: {reached} · interested: {int}",
        all_done="Nothing due today in this campaign.", next_up="Next up", call="📞 Call", wa="💬 WhatsApp",
        history="Last purchases", prev_calls="Previous calls", outcome="Outcome", notes="Notes",
        next_date="Call again on", save="Save and next", saved="Saved: {o}", queue="Queue", no_phone="no phone",
        bt_train="Train until", bt_test="Test from / to", bt_run="Run backtest",
        bt_note="Trained only on the past, tested on later months. The baseline ranks customers by recency alone: "
                "the model has to beat it to be worth anything.",
        calib="Calibration: predicted vs observed buy rate, by decile",
        gain="Share of buyers found vs share of the list contacted",
        t_intro="The model finds customers likely to buy — many would buy anyway. Each campaign splits its list at "
                "random: one group is called, the other is not. After {h} days, the difference is what the calls added.",
        t_wait="The window closes on {d}. Calls so far: see the **Calls** tab.",
        t_itt="Compared as assigned: every customer in the call group counts, reached or not. That is what keeps "
              "the comparison fair.",
        rate_c="Bought — called group", rate_k="Bought — control", diff="Difference (95% range)",
        inc="Extra sales from the calls",
    ),
    "es": dict(
        title="Recompra de clientes", sub="Qué clientes van a volver a comprar en los próximos {h} días",
        data="Datos", demo="Datos sintéticos de demo — ninguna empresa real", rows="{n:,} compras · {c:,} clientes · {a} a {b}",
        caller="Quién llama", tab_list="A quién llamar", tab_calls="Llamados", tab_work="¿Funciona?",
        tab_test="Prueba de llamados",
        cutoff="Puntuar al", top="Tamaño de la lista", min_days="Dejar afuera a los que compraron en los últimos … días",
        only_phone="Solo clientes con teléfono", p="P(compra)", amt="Si compra", ev="Valor esperado",
        why="Por qué", days="Días desde la última", n="Compras", name="Cliente", phone="Teléfono", dl="Bajar la lista (CSV)",
        expected="Compradores esperados en la lista: **{e:.0f}** de {n} · valor esperado **{cur} {v:,.0f}**",
        model_info="Modelo entrenado con cortes del {a} al {b} · {n:,} filas · probabilidades calibradas con {c}",
        new_camp="Convertir esta lista en una campaña de llamados", camp_name="Nombre de la campaña",
        control="Parte que no se llama (grupo de control)", create="Crear campaña",
        mde="Con {n} llamados y {c} sin llamar, a una tasa de compra de {b:.1%}, la prueba puede ver una diferencia de "
            "**{m:.1%}** puntos o más.",
        created="Campaña #{id} creada: {n} clientes para llamar, {c} de control. Andá a la pestaña **Llamados**.",
        no_camp="Todavía no hay campañas. Creá una desde **A quién llamar**.", camp="Campaña",
        prog="{done} de {tot} terminados · {due} para hoy · llamadas: {calls} · atendieron: {reached} · interesados: {int}",
        all_done="No queda nadie para llamar hoy en esta campaña.", next_up="Ahora", call="📞 Llamar", wa="💬 WhatsApp",
        history="Últimas compras", prev_calls="Llamados anteriores", outcome="Resultado", notes="Observaciones",
        next_date="Volver a llamar el", save="Guardar y seguir", saved="Guardado: {o}", queue="Cola", no_phone="sin teléfono",
        bt_train="Entrenar hasta", bt_test="Probar desde / hasta", bt_run="Correr la prueba",
        bt_note="Se entrena solo con el pasado y se prueba con meses posteriores. La línea base ordena solo por "
                "recencia: el modelo tiene que ganarle para que valga algo.",
        calib="Calibración: tasa de compra predicha contra la real, por decil",
        gain="Parte de los compradores encontrados contra parte de la lista llamada",
        t_intro="El modelo encuentra a los que probablemente compren, y muchos comprarían igual. Cada campaña sortea "
                "su lista: a un grupo se lo llama y al otro no. A los {h} días, la diferencia es lo que agregaron los llamados.",
        t_wait="La ventana cierra el {d}. Lo llamado hasta ahora está en la pestaña **Llamados**.",
        t_itt="Se compara como se sorteó: cuenta todo el grupo llamado, haya atendido o no. Es lo que mantiene "
              "pareja la comparación.",
        rate_c="Compró — grupo llamado", rate_k="Compró — control", diff="Diferencia (rango 95%)",
        inc="Ventas extra por los llamados",
    ),
}

st.set_page_config(page_title="Customer repurchase", layout="wide")
lang = st.sidebar.radio("Language / Idioma", ["en", "es"], index=0 if os.getenv("APP_LANG", "en") == "en" else 1,
                        horizontal=True)
t = T[lang]
lab = LABELS[lang]
horizon = st.sidebar.number_input("Horizon (days)" if lang == "en" else "Horizonte (días)", 30, 365, 90, 30)
caller = st.sidebar.text_input(t["caller"], value=os.getenv("REPURCHASE_CALLER", ""))
max_rec = 3 * 365
cur = os.getenv("REPURCHASE_CURRENCY", "USD")
spec = os.getenv("REPURCHASE_SOURCE")
demo = (spec or "synthetic") == "synthetic"


@st.cache_data(show_spinner=False)
def load_tx(spec: str | None):
    return sources.load(spec)


@st.cache_data(show_spinner=False)
def load_contacts(ids: tuple) -> pd.DataFrame:
    spec = os.getenv("REPURCHASE_CONTACTS") or os.getenv("REPURCHASE_NAMES")
    if not spec:
        return demo_contacts(ids) if demo else pd.DataFrame(columns=["customer_id", "name", "phone"])
    mod, _, fn = spec.partition(":")
    c = getattr(importlib.import_module(mod), fn)()
    c["customer_id"] = c["customer_id"].astype(str)
    return c.reindex(columns=["customer_id", "name", "phone"])


@st.cache_resource(show_spinner=False)
def train(spec, cutoff, horizon):
    """Learn only from what was known before `cutoff`, then recalibrate on the latest complete windows."""
    tx = load_tx(spec)
    return RepurchaseModel.train_for_today(tx[tx["date"] < cutoff], horizon, max_rec)


store = CallStore()
tx = load_tx(spec)
tx_str = tx.assign(customer_id=tx["customer_id"].astype(str))
contacts = load_contacts(tuple(tx_str["customer_id"].unique())).set_index("customer_id")
st.title(t["title"])
st.caption(t["sub"].format(h=horizon))
st.sidebar.markdown(f"**{t['data']}**")
if demo:
    st.sidebar.info(t["demo"])
st.sidebar.caption(t["rows"].format(n=len(tx), c=tx["customer_id"].nunique(),
                                    a=tx["date"].min().date(), b=tx["date"].max().date()))
data_end = tx["date"].max()
tab_list, tab_calls, tab_work, tab_test = st.tabs([t["tab_list"], t["tab_calls"], t["tab_work"], t["tab_test"]])

# ------------------------------------------------------------------ who to contact
with tab_list:
    c1, c2, c3 = st.columns(3)
    cutoff = pd.Timestamp(c1.date_input(t["cutoff"], value=data_end + pd.Timedelta(days=1)))
    n_top = c2.slider(t["top"], 10, 500, 100, 10)
    min_days = c3.slider(t["min_days"], 0, 180, 30, 5)
    only_phone = st.checkbox(t["only_phone"], value=contacts["phone"].notna().any())
    model = train(spec, min(cutoff, data_end + pd.Timedelta(days=1)), horizon)
    scored = model.score(snapshot(tx.drop(columns="regime", errors="ignore"), cutoff, horizon, max_rec))
    scored["customer_id"] = scored["customer_id"].astype(str)
    scored = scored.join(contacts, on="customer_id")
    # someone who bought last week already has a salesperson on it: a call adds nothing
    pool = scored[scored["days_since_last"] >= min_days]
    if only_phone:
        pool = pool[pool["phone"].notna()]
    top = pool.head(n_top).copy()
    top["why"] = [" · ".join(reasons(r, lang, currency=cur)) for r in top.to_dict("records")]
    st.markdown(t["expected"].format(e=top["p_buy"].sum(), n=len(top), v=top["expected_value"].sum(), cur=cur))
    show = top[["customer_id", "name", "phone", "p_buy", "amount_if_buy", "expected_value",
                "days_since_last", "n_purchases", "why"]]
    st.dataframe(show, hide_index=True, use_container_width=True, column_config={
        "customer_id": "ID", "name": t["name"], "phone": t["phone"],
        "p_buy": st.column_config.ProgressColumn(t["p"], format="percent", min_value=0, max_value=1),
        "amount_if_buy": st.column_config.NumberColumn(f"{t['amt']} ({cur})", format="%.0f"),
        "expected_value": st.column_config.NumberColumn(f"{t['ev']} ({cur})", format="%.0f"),
        "days_since_last": t["days"], "n_purchases": t["n"], "why": t["why"]})
    st.download_button(t["dl"], show.to_csv(index=False).encode(), f"list_{cutoff.date()}.csv", "text/csv")
    st.caption(t["model_info"].format(a=model.meta["trained_from"], b=model.meta["trained_until"],
                                      n=model.meta["trained_rows"], c=model.meta.get("calibrated_on", "—")))

    with st.expander(t["new_camp"], expanded=False):
        name = st.text_input(t["camp_name"], value=f"{t['tab_list']} {cutoff.date()}")
        ctrl = st.slider(t["control"], 0.2, 0.5, 0.5, 0.05)
        n_c = int(round(len(top) * ctrl))
        rate = float(top["p_buy"].mean()) if len(top) else 0.01
        st.markdown(t["mde"].format(n=len(top) - n_c, c=n_c, b=rate,
                                    m=min_detectable_effect(max(min(n_c, len(top) - n_c), 1), rate)))
        if st.button(t["create"], type="primary", disabled=len(top) < 10):
            seed = int(cutoff.strftime("%Y%m%d"))
            asg = assign_groups(top, len(top), treat_share=1 - ctrl, seed=seed)
            cid = store.create_campaign(name, asg, cutoff, horizon, seed, meta=model.meta)
            st.success(t["created"].format(id=cid, n=int((asg["group"] == "contact").sum()),
                                           c=int((asg["group"] == "control").sum())))

# ------------------------------------------------------------------ calls
with tab_calls:
    camps = store.campaigns()
    if camps.empty:
        st.info(t["no_camp"])
    else:
        cid = st.selectbox(t["camp"], camps["id"], format_func=lambda i: f"#{i} · {camps.set_index('id').at[i, 'name']}")
        pr = store.progress(cid)
        st.markdown(t["prog"].format(done=pr["done"], tot=pr["contact"], due=pr["due_today"], calls=pr["calls"],
                                     reached=pr["reached"], int=pr["interested"]))
        st.progress(pr["done"] / max(pr["contact"], 1))
        q = store.queue(cid)
        if q.empty:
            st.success(t["all_done"])
        else:
            r = q.iloc[0]
            st.subheader(f"{t['next_up']}: {r['name'] or r['customer_id']}")
            a, b = st.columns([2, 3])
            with a:
                if r["phone"]:
                    st.markdown(f"### {r['phone']}")
                    st.link_button(t["call"], tel_url(r["phone"]), type="primary")
                    st.link_button(t["wa"], whatsapp_url(r["phone"]))
                else:
                    st.warning(t["no_phone"])
                st.metric(t["p"], f"{r['p_buy']:.0%}")
                st.caption(r["why"] or "")
            with b:
                h = tx_str[tx_str["customer_id"] == r["customer_id"]].tail(5).sort_values("date", ascending=False)
                st.markdown(f"**{t['history']}**")
                st.dataframe(h[["date", "amount"]].assign(date=h["date"].dt.date), hide_index=True,
                             column_config={"amount": st.column_config.NumberColumn(cur, format="%.0f")})
                prev = store.calls(cid)
                prev = prev[prev["customer_id"] == r["customer_id"]]
                if len(prev):
                    st.markdown(f"**{t['prev_calls']}**")
                    st.dataframe(prev[["at", "outcome", "notes", "caller"]].assign(outcome=prev["outcome"].map(lab)),
                                 hide_index=True)
            with st.form(f"call-{cid}-{r['customer_id']}-{r['attempts']}", clear_on_submit=True):
                o = st.radio(t["outcome"], OUTCOMES, format_func=lab.get, horizontal=True)
                notes = st.text_area(t["notes"], height=80)
                nxt = st.date_input(t["next_date"], value=add_business_days(date.today(), 2))
                if st.form_submit_button(t["save"], type="primary"):
                    store.log(cid, r["customer_id"], o, notes, nxt if o == "call_back" else None, caller)
                    st.toast(t["saved"].format(o=lab[o]))
                    st.rerun()
        with st.expander(t["queue"]):
            s = store.status(cid)
            st.dataframe(s[["rank", "name", "phone", "attempts", "last_outcome", "next_call", "done"]]
                         .assign(last_outcome=s["last_outcome"].map(lab)), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ does it work
with tab_work:
    st.write(t["bt_note"])
    span = (tx["date"].min(), data_end)
    default_split = span[0] + (span[1] - span[0]) * 0.65
    c1, c2 = st.columns(2)
    tr_until = pd.Timestamp(c1.date_input(t["bt_train"], value=default_split.normalize()))
    te_from, te_to = c2.date_input(t["bt_test"], value=(
        (tr_until + pd.Timedelta(days=horizon + 31)).date(), (data_end - pd.Timedelta(days=horizon)).date()))
    if st.button(t["bt_run"], type="primary"):
        with st.spinner("…"):
            tr = snapshots(tx, span[0] + pd.Timedelta(days=365), tr_until, horizon, max_recency_days=max_rec)
            te = snapshots(tx, te_from, te_to, horizon, max_recency_days=max_rec)
            res, _, sc = backtest(tr, te, horizon_days=horizon)
        st.dataframe(res.set_index("model").round(3), use_container_width=True)
        c1, c2 = st.columns(2)
        cal = calibration_table(sc["bought"], sc["boosting"]).set_index("bin")[["predicted", "observed"]]
        c1.markdown(f"**{t['calib']}**")
        c1.line_chart(cal)
        gains = {}
        for col in ["recency_only", "boosting"]:
            o = sc.sort_values(col, ascending=False)
            gains[col] = np.cumsum(o["bought"].to_numpy()) / o["bought"].sum()
        x = np.arange(1, len(sc) + 1) / len(sc)
        g = pd.DataFrame(gains, index=x).iloc[:: max(1, len(sc) // 200)]
        g["random"] = g.index
        c2.markdown(f"**{t['gain']}**")
        c2.line_chart(g)

# ------------------------------------------------------------------ contact test
with tab_test:
    st.write(t["t_intro"].format(h=horizon))
    camps = store.campaigns()
    if camps.empty:
        st.info(t["no_camp"])
    else:
        cid = st.selectbox(t["camp"], camps["id"], key="test_camp",
                           format_func=lambda i: f"#{i} · {camps.set_index('id').at[i, 'name']}")
        c = camps.set_index("id").loc[cid]
        out = campaign_outcomes(store, cid, tx)
        if out is None:
            end = pd.Timestamp(c["cutoff"]) + pd.Timedelta(days=int(c["horizon_days"]))
            st.info(t["t_wait"].format(d=end.date()))
        else:
            r = evaluate(out[["customer_id", "group"]], out)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(t["rate_c"], f"{r['buy_rate_contact']:.1%}")
            k2.metric(t["rate_k"], f"{r['buy_rate_control']:.1%}")
            lo, hi = r["buy_rate_diff_ci95"]
            k3.metric(t["diff"], f"{r['buy_rate_diff']:+.1%}", f"{lo:+.1%} … {hi:+.1%}", delta_color="off")
            k4.metric(t["inc"], f"{cur} {r['incremental_amount_total']:,.0f}")
            st.caption(t["t_itt"])
