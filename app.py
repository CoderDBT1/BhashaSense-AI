
# ============================================================
# BHASHASENSE AI
# HYBRID CONTEXT-AWARE WORD SENSE DISAMBIGUATION
# STREAMLIT WEB APPLICATION
# ============================================================

#IMPORT REQUIRED LIBRARIES
import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import time
import torch
import plotly.express as px

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from transformers import AutoTokenizer, AutoModel

import os

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

# IMPORT REQUIRED LIBRARIES

import streamlit as st
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModel
# ------------------------------------------------------------
#PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="BhashaSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ------------------------------------------------------------
#CUSTOM DASHBOARD CSS
# ------------------------------------------------------------

st.markdown("""
<style>

/* YOUR EXISTING CSS */

/* WSD PREDICTION RESULT CARD */

.prediction-card {
    background-color: #FFFFFF;
    border: 1px solid #D9E2F0;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 22px;
    margin-top: 15px;
    margin-bottom: 20px;
    color: #172554 !important;
}

.prediction-card h3 {
    color: #1E3A8A !important;
}

.prediction-card p {
    color: #1F2937 !important;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
#LOAD SENSE INVENTORY
# ------------------------------------------------------------

DATA_PATH = Path(__file__).parent / "hindi_sense_inventory.json"

with open(DATA_PATH, "r", encoding="utf-8") as file:

    sense_inventory = json.load(file)


# ------------------------------------------------------------
#PROJECT STATISTICS
# ------------------------------------------------------------

TOTAL_WORDS = len(sense_inventory)

TOTAL_SENSES = sum(
    len(senses)
    for senses in sense_inventory.values()
)

TOTAL_EXAMPLES = sum(
    len(details["examples"])
    for senses in sense_inventory.values()
    for details in senses.values()
)


# ------------------------------------------------------------
#TEXT PREPROCESSING
# ------------------------------------------------------------

def preprocess_hindi(text):

    text = re.sub(r'[^\w\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text.lower()


# ------------------------------------------------------------
#LOAD MULTILINGUAL BERT MODEL
# ------------------------------------------------------------

@st.cache_resource(show_spinner="Loading multilingual BERT...")

def load_bert():

    model_name = "bert-base-multilingual-cased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModel.from_pretrained(model_name)

    model.eval()

    return tokenizer, model


# ------------------------------------------------------------
#GENERATE CONTEXTUAL EMBEDDINGS
# ------------------------------------------------------------

def generate_embedding(sentence):

    tokenizer, model = load_bert()

    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        return_special_tokens_mask=True
    )

    special_mask = inputs.pop("special_tokens_mask")

    with torch.inference_mode():

        outputs = model(**inputs)

        hidden_states = outputs.last_hidden_state

        valid_mask = (
            inputs["attention_mask"] *
            (1 - special_mask)
        ).unsqueeze(-1)

        embedding = (
            hidden_states * valid_mask
        ).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

    return embedding.numpy()[0]


# ------------------------------------------------------------
#CREATE CACHED SENSE EMBEDDINGS
# ------------------------------------------------------------

@st.cache_data(show_spinner="Preparing sense embeddings...")

def create_sense_embeddings(target_word):

    sense_embeddings = {}

    for sense, details in sense_inventory[target_word].items():

        embeddings = [
            generate_embedding(example)
            for example in details["examples"]
        ]

        sense_embeddings[sense] = np.mean(
            embeddings,
            axis=0
        )

    return sense_embeddings


# ------------------------------------------------------------
#STATISTICAL WSD MODEL
# ------------------------------------------------------------

def statistical_wsd(sentence, target_word):

    senses = sense_inventory[target_word]

    examples = []
    labels = []

    for sense, details in senses.items():

        for example in details["examples"]:

            examples.append(
                preprocess_hindi(example)
            )

            labels.append(sense)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        sublinear_tf=True
    )

    example_vectors = vectorizer.fit_transform(examples)

    sentence_vector = vectorizer.transform([
        preprocess_hindi(sentence)
    ])

    similarities = cosine_similarity(
        sentence_vector,
        example_vectors
    )[0]

    scores = {}

    for sense in senses:

        sense_scores = [
            similarities[i]
            for i in range(len(labels))
            if labels[i] == sense
        ]

        scores[sense] = float(
            np.mean(sense_scores)
        )

    prediction = max(scores, key=scores.get)

    return prediction, scores


# ------------------------------------------------------------
#TRANSFORMER WSD MODEL
# ------------------------------------------------------------

def transformer_wsd(sentence, target_word):

    sentence_embedding = generate_embedding(sentence)

    sense_embeddings = create_sense_embeddings(target_word)

    scores = {}

    for sense, embedding in sense_embeddings.items():

        score = cosine_similarity(
            sentence_embedding.reshape(1, -1),
            embedding.reshape(1, -1)
        )[0][0]

        scores[sense] = float(score)

    prediction = max(scores, key=scores.get)

    return prediction, scores


# ------------------------------------------------------------
#NORMALIZE MODEL SCORES
# ------------------------------------------------------------

def normalize_scores(scores):

    values = np.array(list(scores.values()))

    minimum = values.min()

    maximum = values.max()

    if maximum == minimum:

        normalized = np.ones(len(values)) * 0.5

    else:

        normalized = (
            (values - minimum) /
            (maximum - minimum)
        )

    return dict(zip(scores.keys(), normalized))


# ------------------------------------------------------------
#HYBRID ENSEMBLE MODEL
# ------------------------------------------------------------

def hybrid_wsd(
    sentence,
    target_word,
    stat_weight=0.4
):

    transformer_weight = 1 - stat_weight

    stat_prediction, stat_scores = statistical_wsd(
        sentence,
        target_word
    )

    tr_prediction, tr_scores = transformer_wsd(
        sentence,
        target_word
    )

    normalized_stat = normalize_scores(stat_scores)

    normalized_tr = normalize_scores(tr_scores)

    combined_scores = {}

    for sense in sense_inventory[target_word]:

        combined_scores[sense] = (
            stat_weight * normalized_stat[sense]
            +
            transformer_weight * normalized_tr[sense]
        )

    prediction = max(
        combined_scores,
        key=combined_scores.get
    )

    return {
        "prediction": prediction,
        "stat_prediction": stat_prediction,
        "transformer_prediction": tr_prediction,
        "stat_scores": normalized_stat,
        "transformer_scores": normalized_tr,
        "hybrid_scores": combined_scores
    }


# ------------------------------------------------------------
#SIDEBAR NAVIGATION
# ------------------------------------------------------------

st.sidebar.markdown("# 🧠 BhashaSense AI")

st.sidebar.caption("HYBRID NLP INTELLIGENCE")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "WSD Studio",
        "Model Comparison",
        "Analytics",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### MODEL STATUS")

st.sidebar.success("Statistical Model Ready")

st.sidebar.info("mBERT loads on first use")

st.sidebar.success("Hybrid Ensemble Ready")

st.sidebar.divider()

st.sidebar.caption("Developed using Python, NLP and Transformers")


# ------------------------------------------------------------
#OVERVIEW DASHBOARD
# ------------------------------------------------------------

if page == "Overview":

    st.markdown(
        '<div class="main-title">BhashaSense AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Hybrid Context-Aware Word Sense Disambiguation '
        'for Low-Resource Indian Languages'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    #DISPLAY PROJECT METRICS
    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (col1, TOTAL_WORDS, "Ambiguous Words"),
        (col2, TOTAL_SENSES, "Sense Categories"),
        (col3, TOTAL_EXAMPLES, "Reference Sentences"),
        (col4, 3, "WSD Approaches")
    ]

    for column, value, label in metrics:

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-number">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    #DISPLAY PROJECT INTRODUCTION
    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "BhashaSense AI is a context-aware Word Sense "
        "Disambiguation system designed to identify the "
        "correct meaning of ambiguous Hindi words."
    )

    #DISPLAY MODEL ARCHITECTURE
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Statistical WSD")

        st.info(
            "TF-IDF character n-grams (2–4) "
            "with cosine similarity."
        )

    with col2:

        st.markdown("### Transformer WSD")

        st.info(
            "Multilingual BERT contextual embeddings "
            "with cosine similarity."
        )

    st.markdown("### Hybrid Ensemble")

    st.success(
        "Combines normalized statistical and transformer "
        "scores using configurable weights."
    )

    st.markdown("### Supported Hindi Ambiguous Words")

    st.dataframe(
        pd.DataFrame({
            "Word": list(sense_inventory.keys()),
            "Number of Senses": [
                len(senses)
                for senses in sense_inventory.values()
            ]
        }),
        use_container_width=True,
        hide_index=True
    )


# ------------------------------------------------------------
#WORD SENSE DETECTION STUDIO
# ------------------------------------------------------------

elif page == "WSD Studio":

    st.markdown("## 🔍 Word Sense Detection Studio")

    st.caption(
        "Enter a Hindi sentence and identify the meaning "
        "of an ambiguous word."
    )

    #SELECT TARGET WORD
    target_word = st.selectbox(
        "Select ambiguous Hindi word",
        list(sense_inventory.keys())
    )

    #ENTER INPUT SENTENCE
    sentence = st.text_area(
        "Enter your Hindi sentence",
        value="काल ने उसकी जिंदगी समाप्त कर दी",
        height=110
    )

    #SELECT MODEL
    model_choice = st.selectbox(
        "Select WSD model",
        [
            "Statistical WSD",
            "Transformer WSD",
            "Hybrid WSD"
        ]
    )

    #SELECT HYBRID WEIGHT
    stat_weight = 0.4

    if model_choice == "Hybrid WSD":

        stat_weight = st.slider(
            "Statistical Model Weight",
            0.0,
            1.0,
            0.4,
            0.05
        )

        st.write(
            f"Transformer Model Weight: "
            f"{1 - stat_weight:.2f}"
        )

    #RUN PREDICTION
    if st.button(
        "🚀 Analyse Sentence",
        use_container_width=True
    ):

        if not sentence.strip():

            st.warning("Please enter a sentence.")

        elif target_word not in sentence:

            st.warning(
                "The selected target word is not present "
                "in the sentence. Please check your input."
            )

        else:

            with st.spinner("Analysing sentence..."):

                start_time = time.perf_counter()

                if model_choice == "Statistical WSD":

                    prediction, scores = statistical_wsd(
                        sentence,
                        target_word
                    )

                elif model_choice == "Transformer WSD":

                    prediction, scores = transformer_wsd(
                        sentence,
                        target_word
                    )

                else:

                    result = hybrid_wsd(
                        sentence,
                        target_word,
                        stat_weight
                    )

                    prediction = result["prediction"]

                    scores = result["hybrid_scores"]

                elapsed = (
                    time.perf_counter() - start_time
                ) * 1000

            #DISPLAY PREDICTED MEANING
            st.markdown(
                f"""
                <div class="result-card">
                    <h3>Predicted Meaning</h3>
                    <h1>{prediction}</h1>
                    <p>Target Word: {target_word}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            #DISPLAY INFERENCE TIME
            st.metric(
                "Inference Time",
                f"{elapsed:.2f} ms"
            )

            #DISPLAY SENSE SCORES
            st.markdown("### Sense-wise Score Breakdown")

            score_df = pd.DataFrame({
                "Sense": list(scores.keys()),
                "Score": list(scores.values())
            })

            fig = px.bar(
                score_df,
                x="Sense",
                y="Score",
                color="Score",
                color_continuous_scale="Blues",
                text_auto=".3f",
                title="Meaning Similarity Comparison"
            )

            fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            #DISPLAY ALL POSSIBLE SENSES
            for sense, details in sense_inventory[
                target_word
            ].items():

                st.markdown(f"**{sense}**")

                st.caption(details["gloss"])


# ------------------------------------------------------------
#MODEL COMPARISON DASHBOARD
# ------------------------------------------------------------

elif page == "Model Comparison":

    st.markdown("## ⚖️ Model Comparison")

    st.write(
        "Compare predictions from all three WSD approaches "
        "for the same input sentence."
    )

    word = st.selectbox(
        "Select target word",
        list(sense_inventory.keys()),
        key="comparison_word"
    )

    sentence = st.text_input(
        "Enter Hindi sentence",
        "काल ने उसकी जिंदगी समाप्त कर दी",
        key="comparison_sentence"
    )

    weight = st.slider(
        "Statistical Weight",
        0.0,
        1.0,
        0.4,
        0.05,
        key="comparison_weight"
    )

    if st.button("Compare All Models"):

        if word not in sentence:

            st.warning("Target word is missing from sentence.")

        else:

            with st.spinner("Comparing models..."):

                stat_pred, stat_scores = statistical_wsd(
                    sentence, word
                )

                tr_pred, tr_scores = transformer_wsd(
                    sentence, word
                )

                hybrid_result = hybrid_wsd(
                    sentence, word, weight
                )

            #DISPLAY MODEL PREDICTIONS
            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Statistical",
                    stat_pred
                )

            with col2:

                st.metric(
                    "Transformer",
                    tr_pred
                )

            with col3:

                st.metric(
                    "Hybrid",
                    hybrid_result["prediction"]
                )

            #CREATE COMPARISON DATAFRAME
            comparison_df = pd.DataFrame({
                "Sense": list(stat_scores.keys()),
                "Statistical": list(
                    normalize_scores(stat_scores).values()
                ),
                "Transformer": list(
                    normalize_scores(tr_scores).values()
                ),
                "Hybrid": list(
                    hybrid_result["hybrid_scores"].values()
                )
            }).set_index("Sense")

            #VISUALIZE MODEL COMPARISON
            st.markdown("### Model Score Comparison")

            st.bar_chart(comparison_df)

            st.dataframe(
                comparison_df,
                use_container_width=True
            )


# ------------------------------------------------------------
#ANALYTICS DASHBOARD
# ------------------------------------------------------------

elif page == "Analytics":

    st.markdown("## 📊 Model Performance Analytics")

    #LOAD EVALUATION DATA
    evaluation_path = (
        Path(__file__).parent /
        "model_evaluation_results.csv"
    )

    latency_path = (
        Path(__file__).parent /
        "latency_results.csv"
    )

    if evaluation_path.exists():

        evaluation_df = pd.read_csv(evaluation_path)

        st.markdown("### Evaluation Metrics")

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True
        )

        #PLOT MODEL ACCURACY
        if "Accuracy" in evaluation_df.columns:

            fig = px.bar(
                evaluation_df,
                x="Model",
                y="Accuracy",
                color="Model",
                title="Model Accuracy Comparison",
                range_y=[0, 1]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        #PLOT F1 SCORE
        if "F1-Score" in evaluation_df.columns:

            fig = px.bar(
                evaluation_df,
                x="Model",
                y="F1-Score",
                color="Model",
                title="Model F1-Score Comparison",
                range_y=[0, 1]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.info(
            "Upload model_evaluation_results.csv "
            "to display evaluation metrics."
        )

    #DISPLAY LATENCY ANALYSIS
    if latency_path.exists():

        latency_df = pd.read_csv(latency_path)

        st.markdown("### Inference Latency")

        if "Latency (ms)" in latency_df.columns:

            average_latency = (
                latency_df.groupby("Model")["Latency (ms)"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                average_latency,
                x="Model",
                y="Latency (ms)",
                color="Model",
                title="Average Model Inference Latency"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.info("Latency results are not available yet.")


# ------------------------------------------------------------
#ABOUT PROJECT
# ------------------------------------------------------------

elif page == "About Project":

    st.markdown("## 📚 About BhashaSense AI")

    st.write(
        "BhashaSense AI is an academic NLP project that "
        "explores hybrid Word Sense Disambiguation "
        "for low-resource Indian languages."
    )

    st.markdown("### Research Objectives")

    st.markdown("""
    - Develop a Hindi sense inventory.
    - Implement statistical WSD using TF-IDF.
    - Implement contextual embeddings using mBERT.
    - Combine models using a weighted ensemble.
    - Provide an interactive real-time interface.
    - Evaluate accuracy, F1-score and latency.
    """)

    st.markdown("### Technology Stack")

    st.dataframe(
        pd.DataFrame({
            "Component": [
                "Programming",
                "Statistical NLP",
                "Transformer",
                "Deep Learning",
                "Dashboard",
                "Visualisation"
            ],
            "Technology": [
                "Python",
                "Scikit-learn",
                "Multilingual BERT",
                "PyTorch",
                "Streamlit",
                "Plotly"
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Future Scope")

    st.info(
        "Extend the system to Marathi, Bengali, Tamil, "
        "Telugu and Kannada using suitable multilingual "
        "sense inventories and evaluation datasets."
    )


# ------------------------------------------------------------
#FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "BhashaSense AI | Hybrid Context-Aware Word Sense "
    "Disambiguation | Research Prototype By Debarshi"
)
