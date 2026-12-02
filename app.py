import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import Groq, GroqError


RAIZ = Path(__file__).resolve().parent

st.set_page_config(page_title="Predicción de riesgo actuarial")

st.title("Predicción de riesgo actuarial")
st.caption(
    "Ricardo Arriaga · Universidad Tecnológica de Honduras (UTH) · "
    "Computación en la Nube"
)


@st.cache_resource
def cargar_modelos():
    carpeta = RAIZ / "models"
    kmeans = joblib.load(carpeta / "kmeans_riesgo_actuarial.pkl")
    svm = joblib.load(carpeta / "svm_riesgo_actuarial.pkl")

    with (carpeta / "model_metadata.json").open(encoding="utf-8") as archivo:
        metadata = json.load(archivo)

    return kmeans, svm, metadata


def generar_explicacion_groq(grupo, nivel_grupo, nivel_svm):
    cliente_groq = Groq(
        api_key=st.secrets["GROQ_API_KEY"],
        timeout=15.0,
        max_retries=0,
    )

    respuesta = cliente_groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde en español con palabras sencillas. Escribe un párrafo "
                    "breve que explique el resultado de esta práctica académica. "
                    "Después, escribe exactamente tres recomendaciones numeradas "
                    "para interpretar o verificar los resultados. Distingue el nivel "
                    "de costo asociado con la mediana del grupo K-Means de la "
                    "categoría individual estimada por SVM. Usa solo los resultados "
                    "proporcionados y evita consejos médicos o afirmaciones sobre "
                    "primas, coberturas y probabilidades de siniestros."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"K-Means asignó el registro al grupo {grupo}. La mediana de "
                    f"cargos de ese grupo corresponde al nivel {nivel_grupo}. "
                    f"SVM estimó el nivel individual {nivel_svm} sin usar el "
                    "cargo médico ingresado."
                ),
            },
        ],
        reasoning_effort="low",
        max_completion_tokens=1000,
    )

    return (respuesta.choices[0].message.content or "").strip()


kmeans, svm, metadata = cargar_modelos()

with st.form("evaluacion"):
    izquierda, derecha = st.columns(2)

    edad = izquierda.number_input("Edad", min_value=18, value=35)
    sexo = derecha.selectbox("Sexo", ["female", "male"])

    imc = izquierda.number_input(
        "Índice de masa corporal (IMC)", min_value=1.0, value=28.0
    )
    hijos = derecha.number_input("Número de hijos", min_value=0, value=1)

    fumador = izquierda.selectbox("¿Fuma?", ["no", "yes"])
    region = derecha.selectbox(
        "Región", ["northeast", "northwest", "southeast", "southwest"]
    )

    cargos = st.number_input(
        "Cargos médicos estimados", min_value=0.0, value=12000.0
    )

    evaluar = st.form_submit_button("Evaluar")

if evaluar:
    cliente = pd.DataFrame([{
        "age": edad,
        "sex": sexo,
        "bmi": imc,
        "children": hijos,
        "smoker": fumador,
        "region": region,
        "charges": cargos,
    }])

    grupo = int(kmeans.predict(cliente[metadata["features_kmeans"]])[0])
    nivel_grupo = metadata["kmeans"]["mapa_riesgo"][str(grupo)]
    nivel_svm = str(svm.predict(cliente[metadata["features_svm"]])[0])

    st.subheader("Resultado de la evaluación")
    izquierda, derecha = st.columns(2)
    izquierda.metric("Nivel de costo del grupo", nivel_grupo)
    izquierda.caption(f"Grupo K-Means {grupo}")
    derecha.metric("Costo estimado por SVM", nivel_svm)

    st.info(
        f"K-Means usó el cargo ingresado para asignar el grupo {grupo}. "
        f"La mediana de cargos de ese grupo corresponde al nivel {nivel_grupo}. "
        f"SVM estimó el nivel {nivel_svm} con los otros seis campos."
    )

    with st.spinner("Generando explicación con Groq…"):
        try:
            texto = generar_explicacion_groq(grupo, nivel_grupo, nivel_svm)
        except (KeyError, FileNotFoundError):
            st.warning(
                "Revisa que GROQ_API_KEY esté configurada en "
                ".streamlit/secrets.toml."
            )
        except GroqError as error:
            st.warning(f"No se pudo consultar a Groq ({type(error).__name__}).")
        else:
            if texto:
                st.subheader("Explicación y recomendaciones de Groq")
                st.markdown(texto)
            else:
                st.warning("Groq devolvió una respuesta vacía.")

st.subheader("Vista rápida de la base de datos")
st.dataframe(pd.read_csv(RAIZ / "data" / "insurance.csv", nrows=10))