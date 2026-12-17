
import streamlit as st

from app import adaptive_rag


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AdaptiveRAG | Knowledge Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #263449;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 5rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #172554, #111827);
    border: 1px solid #293b59;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 26px;
}

.hero-title {
    color: #ffffff;
    font-size: 32px;
    font-weight: 750;
    margin-bottom: 5px;
}

.hero-subtitle {
    color: #a5b4fc;
    font-size: 14px;
}

.metric-card {
    background: #172033;
    border: 1px solid #29364d;
    border-radius: 13px;
    padding: 17px;
    min-height: 95px;
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
}

.metric-value {
    color: #f8fafc;
    font-size: 25px;
    font-weight: 750;
    margin-top: 5px;
}

.stChatMessage {
    background: #111c2e;
    border: 1px solid #29364d;
    border-radius: 14px;
}

.footer {
    color: #64748b;
    font-size: 12px;
    text-align: center;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_evidence(result):

    evidence = result.get("evidence")

    if not evidence:
        return

    st.markdown("### Evidence analysis")

    label = evidence.get("label", "UNKNOWN")

    if label == "SUFFICIENT":
        st.success("Evidence verification: SUFFICIENT")

    elif label == "PARTIAL":
        st.warning("Evidence verification: PARTIAL")

    else:
        st.error(f"Evidence verification: {label}")

    st.caption(evidence.get("reason", ""))

    # --------------------------------------------------------
    # CONCEPT DECOMPOSITION
    # --------------------------------------------------------

    concepts = result.get("concepts", [])

    with st.expander(
        f"🧩 Concept decomposition ({len(concepts)} concepts)",
        expanded=True
    ):

        for item in concepts:

            name = item.get("concept", "Unknown")
            importance = item.get("importance", "UNKNOWN")

            if importance.upper() == "ESSENTIAL":
                st.markdown(f"🔵 **{name}** — Essential")

            else:
                st.markdown(f"⚪ **{name}** — Supporting")

    # --------------------------------------------------------
    # SUPPORTED EVIDENCE
    # --------------------------------------------------------

    supported = evidence.get("supported_points", [])

    with st.expander(
        f"✓ Supported evidence ({len(supported)})",
        expanded=True
    ):

        if supported:

            for point in supported:

                st.markdown(
                    f"**{point.get('concept', 'Concept')}**"
                )

                st.caption(point.get("claim", ""))

                st.info(point.get("quote", ""))

        else:
            st.caption("No supported evidence.")

    # --------------------------------------------------------
    # MISSING CONCEPTS
    # --------------------------------------------------------

    missing = evidence.get("missing_points", [])

    with st.expander(f"⚠ Missing concepts ({len(missing)})"):

        if missing:

            for item in missing:
                st.write(f"• {item}")

        else:
            st.write("No missing essential concepts.")

    # --------------------------------------------------------
    # RETRIEVED CHUNKS
    # --------------------------------------------------------

    chunks = result.get("retrieved_chunks", [])

    with st.expander(
        f"📚 Retrieved documents ({len(chunks)} chunks)"
    ):

        for index, chunk in enumerate(chunks, 1):

            source = chunk.get("source", "Unknown source")

            with st.expander(f"Chunk {index} · {source}"):

                st.write(chunk.get("content", ""))

    # --------------------------------------------------------
    # SOURCE DOCUMENTS
    # --------------------------------------------------------

    st.markdown("**Source documents**")

    sources = result.get("retrieved_sources", [])

    if sources:

        for source in sources:
            st.markdown(f"📄 `{source}`")

    else:
        st.caption("No source documents recorded.")

    # --------------------------------------------------------
    # EXECUTION METRICS
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.caption(
            "Retrieval retry: "
            + (
                "Performed"
                if result.get("retry_performed")
                else "Not required"
            )
        )

    with col2:

        latency = result.get("total_latency_ms")

        if latency is not None:
            st.caption(
                f"Total processing time: {latency / 1000:.2f} seconds"
            )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🧠 AdaptiveRAG")

    st.caption("Knowledge Intelligence Platform")

    st.divider()

    st.markdown("### SYSTEM CONFIGURATION")

    st.markdown("""
    **Language model**

    Llama 3 · Ollama

    **Embedding model**

    all-MiniLM-L6-v2

    **Vector database**

    ChromaDB

    **Retrieval engine**

    Dense + BM25 + RRF
    """)

    st.divider()

    st.markdown("### RAG PIPELINE")

    stages = [
        "01 · Query classification",
        "02 · Concept decomposition",
        "03 · Hybrid retrieval",
        "04 · Evidence checking",
        "05 · Retrieval retry",
        "06 · Answer generation"
    ]

    for stage in stages:
        st.caption(stage)

    st.divider()

    if st.button("＋ New conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("AdaptiveRAG V0.2")
    st.caption("Local research prototype")


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🧠 AdaptiveRAG</div>

    <div class="hero-subtitle">
        Answer-critical concept decomposition and
        evidence-aware retrieval augmented generation.
    </div>
</div>
""", unsafe_allow_html=True)


st.markdown("### Knowledge Assistant")

st.caption(
    "Ask a question. AdaptiveRAG identifies required concepts, "
    "retrieves relevant evidence and verifies its sufficiency "
    "before generating an answer."
)


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "result" in message:

            show_evidence(message["result"])


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Ask anything from your knowledge base..."
)


# ============================================================
# REAL PIPELINE EXECUTION
# ============================================================

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        pipeline_events = []

        try:

            with st.status(
                "AdaptiveRAG is processing your question...",
                expanded=True
            ) as pipeline_status:

                def progress_callback(stage, message):

                    pipeline_events.append({
                        "stage": stage,
                        "message": message
                    })

                    pipeline_status.write(
                        f"**{stage.replace('_', ' ').title()}** — {message}"
                    )

                result = adaptive_rag(
                    query,
                    verbose=False,
                    progress_callback=progress_callback
                )

                pipeline_status.update(
                    label="AdaptiveRAG processing completed",
                    state="complete",
                    expanded=False
                )

            # ------------------------------------------------
            # FINAL ANSWER
            # ------------------------------------------------

            answer = result.get(
                "answer",
                "No answer was generated."
            )

            st.markdown(answer)

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            if result.get("evidence"):

                evidence = result["evidence"]

                label = evidence.get("label", "UNKNOWN")

                if label == "SUFFICIENT":
                    st.success("Evidence verification: SUFFICIENT")

                elif label == "PARTIAL":
                    st.warning("Evidence verification: PARTIAL")

                else:
                    st.error(f"Evidence verification: {label}")

                col1, col2, col3 = st.columns(3)

                with col1:
                    show_metric(
                        "Retrieved chunks",
                        len(result.get("retrieved_chunks", []))
                    )

                with col2:
                    show_metric(
                        "Identified concepts",
                        len(result.get("concepts", []))
                    )

                with col3:
                    show_metric(
                        "Processing time",
                        f"{result.get('total_latency_ms', 0) / 1000:.1f}s"
                    )

            # ------------------------------------------------
            # EVIDENCE EXPLORER
            # ------------------------------------------------

            show_evidence(result)

            # ------------------------------------------------
            # SAVE RESULT
            # ------------------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "result": result,
                "pipeline_events": pipeline_events
            })

        except Exception as error:

            error_message = (
                f"An error occurred while processing your question: {error}"
            )

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    AdaptiveRAG · Evidence-aware Retrieval Augmented Generation
    <br>
    Built with Python · Streamlit · Ollama · ChromaDB
</div>
""", unsafe_allow_html=True)
