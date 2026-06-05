import streamlit as st

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Academic Paper Summarizer",
    page_icon="📄",
    layout="wide"
)

# -------------------------
# Title
# -------------------------
st.title("📄 Academic Paper Summarizer")

st.markdown("""
This application demonstrates:

- Academic Paper Summarization
- Named Entity Recognition (NER)
- Entity Highlighting
- Knowledge Extraction
""")

# -------------------------
# Sample Summary
# (Will later come from Varsha's BART model)
# -------------------------
summary = """
This paper investigates BERT for academic text summarization.

Results show significant improvement compared to baseline models.

The proposed approach demonstrates strong performance on benchmark datasets.
"""

# -------------------------
# Sample NER Output
# (Will later come from Damir's NER model)
# -------------------------
entities = [
    {"word": "BERT", "label": "MODEL"},
    {"word": "academic text summarization", "label": "TASK"},
    {"word": "baseline models", "label": "MODEL"},
    {"word": "benchmark datasets", "label": "DATASET"}
]

# -------------------------
# Entity Colors
# -------------------------
colors = {
    "MODEL": "#90EE90",
    "TASK": "#87CEFA",
    "DATASET": "#FFD580"
}

# -------------------------
# Highlight Entities
# -------------------------
highlighted_summary = summary

for entity in entities:

    word = entity["word"]
    label = entity["label"]

    color = colors.get(label, "#D3D3D3")

    highlighted_word = f"""
    <span style="
        background-color:{color};
        padding:4px;
        border-radius:5px;
    ">
    {word}
    </span>
    """

    highlighted_summary = highlighted_summary.replace(
        word,
        highlighted_word
    )

# -------------------------
# Summary Section
# -------------------------
st.subheader("📝 Summary")

st.markdown(
    f"""
    <div style="
        padding:20px;
        border-radius:10px;
        border:1px solid #d3d3d3;
        background-color:#f8f9fa;
        font-size:18px;
        line-height:1.8;
    ">
    {highlighted_summary}
    </div>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Statistics
# -------------------------
st.subheader("📊 Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Entities", len(entities))
col2.metric("Models", 2)
col3.metric("Datasets", 1)

# -------------------------
# Entity Badges
# -------------------------
st.subheader("🏷️ Detected Entities")

for entity in entities:

    color = colors.get(entity["label"], "#D3D3D3")

    st.markdown(
        f"""
        <span style="
            background-color:{color};
            padding:6px 12px;
            border-radius:15px;
            margin-right:10px;
            display:inline-block;
            margin-bottom:10px;
        ">
        {entity['word']} ({entity['label']})
        </span>
        """,
        unsafe_allow_html=True
    )

# -------------------------
# Legend
# -------------------------
st.subheader("🎨 Entity Legend")

st.markdown("""
🟩 **MODEL**

🟦 **TASK**

🟧 **DATASET**
""")

# -------------------------
# Sidebar
# -------------------------
with st.sidebar:

    st.header("Project Information")

    st.write("Deep Learning Final Project")

    st.write("Academic Paper Summarizer & Knowledge Extractor")

    st.write("Role: Iva")

    st.write("Responsibilities:")
    st.write("- Summary View")
    st.write("- Entity Highlighting")
    st.write("- Styling")