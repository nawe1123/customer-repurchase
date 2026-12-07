"""Demo: open quotes followed up by a voice bot. Synthetic data only, nothing is called.

    streamlit run app/demo_bot.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from repurchase.calls import demo_contacts, tel_url, whatsapp_url
from repurchase.experiment import min_detectable_effect

st.set_page_config(page_title="Presupuestos y bot de llamados (demo)", layout="wide")

PRODUCTOS = ["producto A", "producto B", "producto C", "producto D", "producto E", "producto F"]
RESULTADOS = {
    "interesado": ("Interesado", "Sigue interesado, pregunta si el flete llega el jueves."),
    "pide_precio": ("Pide precio", "Dice que otro le pasó más barato y pide que lo llamen."),
    "compro_otro": ("Compró a otro", "Ya compró en otro lado. No quiere más llamados."),
    "no_atiende": ("No atiende", "No atendió. Se reintenta mañana."),
    "no_interesa": ("No le interesa", "Ya no necesita el material."),
}
PESOS = [0.22, 0.10, 0.18, 0.38, 0.12]


@st.cache_data
def presupuestos(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 30
    df = pd.DataFrame({
        "presupuesto": [f"P{1200 + i}" for i in range(n)],
        "cliente": [f"Cliente ejemplo {i + 1:02d}" for i in range(n)],
        "dias": rng.integers(2, 8, n),
        "productos": rng.choice(PRODUCTOS, n),
        "monto": (rng.lognormal(13.2, 0.8, n) // 1000 * 1000).astype(int),
    })
    df["prob"] = np.clip(0.09 - 0.008 * (df.dias - 2) + rng.normal(0, 0.03, n) + 0.02 * (df.monto > 8e5), 0.01, 0.3)
    df["telefono"] = demo_contacts(df.presupuesto).phone
    orden = rng.permutation(n)
    df["grupo"] = np.array(["Bot", "Vendedora", "Sin llamado"])[orden % 3]
    return df.sort_values("prob", ascending=False).reset_index(drop=True)


df = presupuestos()
if "resultado" not in st.session_state:
    st.session_state.resultado = {}

st.title("Presupuestos abiertos y bot de llamados")
st.caption("Demo con datos inventados. El bot no llama a nadie: los resultados se simulan.")

t_cola, t_ventas, t_medir = st.tabs(["Cola del bot", "Cola de la vendedora", "¿Funciona?"])

with t_cola:
    bot = df[df.grupo == "Bot"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Abiertos de 2 a 7 días", len(df))
    c2.metric("Le tocan al bot", len(bot))
    c3.metric("A la vendedora", int((df.grupo == "Vendedora").sum()))
    c4.metric("Sin llamado (control)", int((df.grupo == "Sin llamado").sum()))

    if st.button("Simular la ronda de las 10:30", type="primary"):
        rng = np.random.default_rng()
        for p in bot.presupuesto:
            st.session_state.resultado[p] = rng.choice(list(RESULTADOS), p=PESOS)
    if st.session_state.resultado and st.button("Reiniciar"):
        st.session_state.resultado = {}
        st.rerun()

    vista = bot.assign(
        estado=bot.presupuesto.map(lambda p: RESULTADOS[st.session_state.resultado[p]][0]
                                   if p in st.session_state.resultado else "Pendiente"))
    st.dataframe(
        vista[["presupuesto", "cliente", "dias", "productos", "monto", "prob", "estado"]],
        hide_index=True, use_container_width=True,
        column_config={
            "dias": st.column_config.NumberColumn("Días abierto"),
            "monto": st.column_config.NumberColumn("Monto (ARS)", format="localized"),
            "prob": st.column_config.ProgressColumn("Prob. de venta", format="percent", min_value=0, max_value=0.3),
        })

with t_ventas:
    res = st.session_state.resultado
    pasan = df[df.presupuesto.map(lambda p: res.get(p) in ("interesado", "pide_precio"))]
    propios = df[df.grupo == "Vendedora"]
    st.subheader(f"Del bot: {len(pasan)} para atender")
    if pasan.empty:
        st.info("Todavía no hay interesados. Simulá la ronda en «Cola del bot».")
    for r in pasan.itertuples():
        etiqueta, charla = RESULTADOS[res[r.presupuesto]]
        with st.container(border=True):
            a, b = st.columns([4, 1])
            a.markdown(f"**{r.cliente}** · {r.presupuesto} · {r.dias} días · {r.productos} · ARS {r.monto:,.0f}")
            b.markdown(f":green-badge[{etiqueta}]" if res[r.presupuesto] == "interesado" else f":orange-badge[{etiqueta}]")
            st.caption(f"Bot: «{charla}» · Prob. de venta {r.prob:.0%}")
            x, y, _ = st.columns([1, 1, 4])
            x.link_button("Llamar", tel_url(r.telefono))
            y.link_button("WhatsApp", whatsapp_url(r.telefono))
            with st.expander("Ver charla completa"):
                st.markdown(f"**Bot:** Hola, te llamo por el presupuesto de {r.productos}. Soy un asistente automático "
                            "y la llamada se graba. ¿Seguís interesado?\n\n"
                            f"**Cliente:** {charla}\n\n**Bot:** Perfecto, le paso tu consulta a una vendedora que te llama hoy.")
            st.radio("¿Qué pasó?", ["Vendido", "Lo piensa", "Perdido"], horizontal=True, key=f"r_{r.presupuesto}", index=None)
    st.subheader(f"Propios: {len(propios)} para llamar")
    st.dataframe(propios[["presupuesto", "cliente", "dias", "productos", "monto", "prob"]], hide_index=True,
                 use_container_width=True,
                 column_config={"monto": st.column_config.NumberColumn("Monto (ARS)", format="localized"),
                                "prob": st.column_config.ProgressColumn("Prob. de venta", format="percent",
                                                                        min_value=0, max_value=0.3)})

with t_medir:
    st.caption("Resultado simulado de una prueba. Los números reales salen de la prueba, no de esta demo.")
    sim = pd.DataFrame({"grupo": ["Bot", "Vendedora", "Sin llamado"], "presupuestos": [400, 400, 400],
                        "ventas": [26, 24, 15]})
    sim["tasa"] = sim.ventas / sim.presupuestos
    control = sim.iloc[2]
    for col, r in zip(st.columns(3), sim.itertuples(), strict=True):
        col.metric(f"{r.grupo} ({r.ventas} de {r.presupuestos})", f"{r.tasa:.1%}")
    st.bar_chart(sim.set_index("grupo").tasa * 100, y_label="% vendido en 30 días", horizontal=True)
    for r in sim.iloc[:2].itertuples():
        dif = r.tasa - control.tasa
        error = 1.96 * np.sqrt(r.tasa * (1 - r.tasa) / r.presupuestos + control.tasa * (1 - control.tasa) / control.presupuestos)
        veredicto = ("vende más que no llamar" if dif - error > 0 else "vende menos que no llamar" if dif + error < 0
                     else "todavía no alcanza para saber")
        st.markdown(f"**{r.grupo}** contra sin llamado: {dif * 100:+.1f} puntos "
                    f"(entre {(dif - error) * 100:+.1f} y {(dif + error) * 100:+.1f}) → {veredicto}.")
    mde = min_detectable_effect(int(control.presupuestos), control.tasa)
    st.caption(f"Con {control.presupuestos} presupuestos por grupo, se detectan diferencias de {mde * 100:.1f} puntos o más. "
               "Si el rango cruza el cero hacen falta más presupuestos, aunque las barras se vean distintas.")
