# mental_health_dashboard_final.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import tempfile
import networkx as nx
from pyvis.network import Network
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import speech_recognition as sr
import spacy
from datetime import datetime
import os

# Set up the page configuration
st.set_page_config(page_title="Mental Health Detection", layout="wide")

# ------------------ CSS for Unique and Impressive Background ------------------
st.markdown(
    """
    <style>
    /* Overall Page Background - Light Pastel Blue */
    .stApp {
        background-color: #e6f2ff; 
    }
    
    /* Input, Textarea, Select Styling (ensures black input text) */
    input, textarea, select { 
        color: black !important; 
        background-color: white !important; 
    }
    ::placeholder { 
        color: #6c757d !important; 
    }
    
    /* Login/Signup Box for Contrast */
    .login-container {
        padding: 40px;
        border-radius: 15px;
        background-color: white; 
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
        margin-top: 50px;
        max-width: 500px;
        margin-left: auto;
        margin-right: auto;
    }
    
    /* Ensuring all main headings, sidebar, and tab labels are DARK for readability on light background */
    h1, h2, h3, h4, .stTabs, .stSidebar, .stRadio > label, .stTextInput > label, .stSelectbox > label, .stSlider > label {
        color: #1f2937 !important; /* Dark text for contrast (almost black) */
    }
    
    /* Main dashboard container background (tabs content) */
    .block-container {
        padding-top: 1rem;
    }
    
    /* Ensuring the Pyvis visualization has a light background */
    .pyvis-container {
        background-color: #f0f0f0; 
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------ Session state initialization ------------------
if "users" not in st.session_state:
    st.session_state.users = {}
if "auth" not in st.session_state:
    st.session_state.auth = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "df" not in st.session_state:
    st.session_state.df = None
if "df_name" not in st.session_state:
    st.session_state.df_name = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "model" not in st.session_state:
    st.session_state.model = None
if "trained" not in st.session_state:
    st.session_state.trained = False
if "model_classes" not in st.session_state:
    st.session_state.model_classes = []
if "kg" not in st.session_state:
    st.session_state.kg = nx.DiGraph()
if "pred_history" not in st.session_state:
    st.session_state.pred_history = []
if "feedback" not in st.session_state:
    st.session_state.feedback = []
# Initialize feedback input key for clearing
if "feedback_key" not in st.session_state:
    st.session_state.feedback_key = 0

# pipeline status (simple simulated statuses stored in session)
if "pipeline_status" not in st.session_state:
    st.session_state.pipeline_status = {
        "ETL Pipeline": "Idle",
        "Graph Updater": "Idle"
    }

# ------------------ Small disorder KB (Reasons/Symptoms) ------------------
DISORDER_KB = {
    "depression": ["sadness", "loss of interest", "fatigue", "sleep issues", "low appetite", "hopelessness"],
    "anxiety": ["worry", "restlessness", "panic", "sleep issues", "irritability"],
    "bipolar": ["mania", "depression", "mood swings", "impulsivity"],
    "adhd": ["inattention", "hyperactivity", "impulsivity"],
    "ocd": ["obsessions", "compulsions", "anxiety"]
}

# ------------------ spaCy model ------------------
@st.cache_resource
def load_spacy_model():
    # Load a small English model
    return spacy.load("en_core_web_sm")

nlp = load_spacy_model()

# ------------------ Utilities ------------------
def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def add_dataset_to_session(df, name="dataset"):
    st.session_state.df = df
    st.session_state.df_name = name

def build_graph_from_dataset(sample_n=200):
    if st.session_state.df is None:
        return
    G = st.session_state.kg
    df_sample = st.session_state.df.sample(min(len(st.session_state.df), sample_n), random_state=1)
    
    # Define node visual properties
    text_props = {"color": "#60a5fa", "size": 15, "shape": "dot", "type": "text"}
    label_props = {"color": "#ef4444", "size": 30, "shape": "box", "type": "label"}
    concept_props = {"color": "#10b981", "size": 20, "shape": "circle", "type": "concept"}
    
    for _, row in df_sample.iterrows():
        t = row["text"].strip()[:120]
        l = str(row["label"])
        l_lower = l.lower()
        
        if t and not G.has_node(t):
            G.add_node(t, **text_props, title=t)
            
        if not G.has_node(l):
            G.add_node(l, **label_props, title=l)
            
        if t:
            G.add_edge(t, l, relation="CONTAINS")
            
        # Add Concepts/Symptoms for impressive graph expansion
        if l_lower in DISORDER_KB:
            for rel in DISORDER_KB[l_lower]:
                if not G.has_node(rel):
                    G.add_node(rel, **concept_props, title=rel)
                # Ensure concepts are linked to the disorder label
                G.add_edge(l, rel, relation="HAS_SYMPTOM")
            
    st.session_state.kg = G

def show_pyvis(G, height=650):
    # Pyvis setup for impressive, less clumsy visualization
    net = Network(height=f"{height}px", width="100%", directed=True, 
                  bgcolor='#f0f0f0', font_color='#333333',
                  heading='Mental Health Knowledge Graph Visualization')
    
    # Customizing node drawing for visual appeal
    for node, data in G.nodes(data=True):
        if 'type' not in data:
            data['type'] = 'unknown'
        
        # Apply visual properties based on node type
        if data['type'] == 'text':
            data.update({'color': "#60a5fa", 'size': 15, 'shape': 'dot'})
        elif data['type'] == 'label':
            data.update({'color': "#ef4444", 'size': 30, 'shape': 'box'})
        elif data['type'] == 'concept':
            data.update({'color': "#10b981", 'size': 20, 'shape': 'circle'})
        else:
             data.update({'color': "#ffcc00", 'size': 10, 'shape': 'square'}) 
        
        if 'title' not in data:
            data['title'] = str(node)
            
    net.from_nx(G)
    
    # Advanced Physics Configuration (Force Atlas 2) for impressive, organic layout
    net.options.physics.enabled = True
    net.options.physics.solver = 'forceAtlas2Based'
    net.options.physics.forceAtlas2Based.gravitationalConstant = -50
    net.options.physics.forceAtlas2Based.centralGravity = 0.005
    net.options.physics.forceAtlas2Based.springConstant = 0.15
    net.options.physics.stabilization.enabled = True
    net.options.physics.stabilization.iterations = 1000 
    
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.save_graph(tmp.name)
    return tmp.name

# ------------------ Model Training ------------------
def train_and_store(df):
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vect = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

    st.session_state.vectorizer = vect
    st.session_state.model = clf
    st.session_state.trained = True
    st.session_state.model_classes = list(clf.classes_)

    fig, ax = plt.subplots(figsize=(6, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
    disp.plot(ax=ax, cmap=plt.cm.Blues, colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return acc, fig

# ------------------ Prediction + Graph Update ------------------
def predict_and_update_graph(text):
    if not st.session_state.trained:
        return None

    vec = st.session_state.vectorizer.transform([text])
    pred = st.session_state.model.predict(vec)[0]

    G = st.session_state.kg
    text_node = text.strip()[:200]
    pred_lower = pred.lower()
    
    # Define visual properties for new nodes
    text_props = {"color": "#60a5fa", "size": 15, "shape": "dot", "type": "text", "title": text_node}
    label_props = {"color": "#ef4444", "size": 30, "shape": "box", "type": "label", "title": pred}
    concept_props = {"color": "#10b981", "size": 20, "shape": "circle", "type": "concept"}


    if not G.has_node(text_node):
        G.add_node(text_node, **text_props)

    if not G.has_node(pred):
        G.add_node(pred, **label_props)

    G.add_edge(text_node, pred, relation="PREDICTS")

    # Add symptom/concept nodes connected to the predicted label
    if pred_lower in DISORDER_KB:
        for rel in DISORDER_KB[pred_lower]:
            if not G.has_node(rel):
                G.add_node(rel, **concept_props, title=rel)
            G.add_edge(pred, rel, relation="HAS_SYMPTOM")

    st.session_state.kg = G

    st.session_state.pred_history.append({
        "user": st.session_state.current_user,
        "text": text,
        "predicted": pred,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    return pred

# ------------------ Triplet Extraction ------------------
def extract_triplets(text):
    doc = nlp(text)
    triplets = []
    for sent in doc.sents:
        subj = obj = verb = ""
        root = next((t for t in sent if t.dep_ == 'ROOT' or t.pos_ == 'VERB'), None)
        if not root:
             continue
             
        verb = root.lemma_
        
        subject_tokens = [t.text for t in sent if "subj" in t.dep_]
        subj = " ".join(subject_tokens)
        
        object_tokens = [t.text for t in sent if "obj" in t.dep_ or t.dep_ == 'attr' or t.dep_ == 'acomp']
        obj = " ".join(object_tokens)
            
        if subj and verb and obj:
            triplets.append((subj, verb, obj))
    return triplets
    
# ------------------ Signup UI ------------------
def signup_ui():
    st.title("🛡️ Mental Health Dashboard")
    with st.container():
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.subheader("📝 Create New Account")
        username = st.text_input("Username", key="signup_username")
        password = st.text_input("Password", type="password", key="signup_password")

        if st.button("Create Account", key="signup_create_btn"):
            if not username or not password:
                st.error("Enter username and password.")
                return
            if username in st.session_state.users:
                st.error("Username exists.")
                return
            st.session_state.users[username] = password
            st.session_state.auth = True
            st.session_state.current_user = username
            st.success("Account created. Logged in.")
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------ Login UI ------------------
def login_ui():
    st.title("🛡️ Mental Health Dashboard")
    with st.container():
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.subheader("🔑 Login to Dashboard")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")

        if st.button("Login", key="login_btn"):
            if username in st.session_state.users and st.session_state.users[username] == password:
                st.session_state.auth = True
                st.session_state.current_user = username
                st.success("Welcome!")
            else:
                st.error("Invalid credentials.")
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------ Admin tools (helpers) ------------------
def merge_nodes_in_graph(G, target, source):
    """
    Merge source node into target node:
    - Redirect all edges (incoming/outgoing) from source to target (avoid self-loops)
    - Remove source node
    """
    if source not in G or target not in G or source == target:
        return False, "Invalid nodes."

    for pred in list(G.predecessors(source)):
        if pred != target:
            G.add_edge(pred, target, **G.get_edge_data(pred, source) or {})
    for succ in list(G.successors(source)):
        if succ != target:
            G.add_edge(target, succ, **G.get_edge_data(source, succ) or {})

    if G.nodes[source]:
        for k, v in G.nodes[source].items():
            if k not in G.nodes[target]:
                G.nodes[target][k] = v

    G.remove_node(source)
    return True, f"Merged '{source}' into '{target}'."

def list_edges_with_attrs(G):
    rows = []
    for u, v, attrs in G.edges(data=True):
        rows.append({
            "source": u,
            "target": v,
            "relation": attrs.get("relation", ""),
            "confirmed": attrs.get("confirmed", False)
        })
    return pd.DataFrame(rows)

# ------------------ Dashboard ------------------
def dashboard_ui():
    st.header(f"🧠 Mental Health Detection Dashboard")

    # ---------------- Dataset Upload ----------------
    st.subheader("📥 Data & Model Management")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], key="upload_csv")

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            df = df.iloc[:, :2]
            df.columns = ["text", "label"]
            df["text"] = df["text"].astype(str).apply(clean_text)
            df = df.dropna()
            add_dataset_to_session(df, name=uploaded.name)
            build_graph_from_dataset()
            st.success(f"Dataset uploaded successfully — **{len(df)}** rows")
        except Exception as e:
            st.error(f"Invalid CSV format: {e}")

    st.markdown("---")

    # Tab titles
    tabs = st.tabs([
        "📄 Dataset", 
        "🔗 Triplet Extraction", 
        "⚙️ Train & Detect",
        "📈 Charts",
        "🌐 Graph",
        "🔎 Semantic Search",
        "💻 Admin",
        "💬 Feedback"
    ])

    # ---------------- Dataset Tab ----------------
    with tabs[0]:
        st.subheader("Dataset Preview")
        if st.session_state.df is None:
            st.info("Upload a dataset first.")
        else:
            st.markdown(f"**Current Dataset:** *{st.session_state.df_name}*")
            rows_to_show = st.slider("Preview rows", 5, 200, 20, key="dataset_preview_rows")
            st.dataframe(st.session_state.df.head(rows_to_show))

    # ---------------- Triplet Extraction ----------------
    with tabs[1]:
        st.subheader("NLP Triplet Extraction")
        txt = st.text_area("Enter text for relationship extraction (Subject-Verb-Object)", key="triplet_text_input", height=140)
        if st.button("Extract Triplets", key="extract_triplets_btn"):
            if txt.strip():
                result = extract_triplets(txt)
                if result:
                    st.success(f"Found {len(result)} triplets!")
                    st.dataframe(pd.DataFrame(result, columns=["subject", "relation", "object"]))
                else:
                    st.info("No triplets found.")

    # ---------------- Train & Detect ----------------
    with tabs[2]:
        st.subheader("Model Training")
        if st.button("Start Training (Logistic Regression)", key="train_model_btn"):
            if st.session_state.df is None:
                st.error("Upload dataset first.")
            else:
                try:
                    acc, fig = train_and_store(st.session_state.df)
                    st.success(f"Model trained successfully! Test Accuracy: **{acc:.3f}**")
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Training failed: {e}")

        st.subheader("Real-time Prediction")
        text = st.text_area("Enter text to predict mental health category", key="dashboard_text_input", height=140)
        if st.button("Predict Disorder Category", key="predict_disorder_btn"):
            if not st.session_state.trained:
                st.error("Train model first.")
            else:
                if not text.strip():
                    st.warning("Enter text to predict.")
                else:
                    try:
                        pred = predict_and_update_graph(text)
                        if pred:
                            st.success(f"Model Prediction: **{pred}**")
                        else:
                            st.error("Prediction failed.")
                    except Exception as e:
                        st.error(f"Prediction error: {e}")

        st.markdown("---")
        st.markdown("**Prediction History (latest 50)**")
        if st.session_state.pred_history:
            st.dataframe(pd.DataFrame(list(reversed(st.session_state.pred_history))).head(50))
        else:
            st.info("No prediction history yet.")

    # ---------------- Charts ----------------
    with tabs[3]:
        st.subheader("Data Visualization")
        if st.session_state.df is None:
            st.info("Upload dataset first.")
        else:
            st.markdown("### Category Distribution (Count)")
            counts = st.session_state.df["label"].value_counts()
            st.bar_chart(counts)
            
            st.markdown("### Category Distribution (Percentage)")
            figp, axp = plt.subplots()
            axp.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
            axp.axis("equal") 
            st.pyplot(figp)

    # ---------------- Graph ----------------
    with tabs[4]:
        st.subheader("Knowledge Graph Visualization (Interactive)")
        G = st.session_state.kg
        st.info(f"Current Graph Status: **{len(G.nodes()):,} Nodes**, **{len(G.edges()):,} Edges**")

        st.markdown("> *The visualization is impressive and dynamic: **Red Boxes** are Categories/Disorders, **Light Blue Dots** are Text Snippets, and **Emerald Green Circles** represent **Symptoms/Concepts** associated with the disorders.*")
        
        if st.button("Generate & Show Full Graph", key="show_full_graph_btn"):
            if len(G.nodes()) == 0:
                st.info("Graph empty. Upload a dataset and sample it first.")
            else:
                html = show_pyvis(G)
                st.components.v1.html(open(html, "r", encoding="utf-8").read(), height=650, scrolling=True)

    # ---------------- Semantic Search ----------------
    with tabs[5]:
        st.subheader("🔎 Graph-based Semantic Search & Subgraph Generation")

        # Labels for these controls are now dark due to CSS
        method = st.radio("Search method", ["Keyword (match node text)", "Semantic (model similarity)"], index=0, key="semantic_method_radio")

        query = st.text_input("Search text / query", key="semantic_search_input")
        topk = st.slider("Top K (for semantic)", 1, 10, 3, key="semantic_topk_slider")
        expand_depth = st.slider("Subgraph neighbor expansion depth", 0, 2, 1, key="semantic_expand_depth")

        if st.button("Search & Visualize Subgraph", key="semantic_search_btn"):
            if method == "Semantic (model similarity)" and not st.session_state.trained:
                st.error("Train model first for semantic similarity.")
            elif not query.strip():
                st.warning("Enter query text.")
            else:
                matched_nodes = []
                G = st.session_state.kg
                if method == "Keyword (match node text)":
                    matched_nodes = [n for n in G.nodes() if query.lower() in str(n).lower()]
                    if len(matched_nodes) == 0 and st.session_state.df is not None:
                        matched_rows = st.session_state.df[st.session_state.df["text"].str.contains(query, case=False, na=False)]
                        matched_nodes = list(matched_rows["text"].head(topk).values)
                else:
                    vecq = st.session_state.vectorizer.transform([query])
                    docs = st.session_state.vectorizer.transform(st.session_state.df["text"])
                    sims = (vecq @ docs.T).toarray().flatten()
                    idxs = sims.argsort()[-topk:][::-1]
                    matched_nodes = list(st.session_state.df.iloc[idxs]["text"].values)

                if not matched_nodes:
                    st.info("No matches found.")
                else:
                    st.success(f"Found **{len(matched_nodes)}** matching seed nodes.")
                    nodeset = set()
                    for n in matched_nodes:
                        if n in G:
                            nodeset.add(n)
                            if expand_depth >= 1:
                                nodeset.update(G.predecessors(n))
                                nodeset.update(G.successors(n))
                            if expand_depth >= 2:
                                for nb in list(G.predecessors(n)) + list(G.successors(n)):
                                    nodeset.update(n_n for n_n in G.predecessors(nb) if n_n in G)
                                    nodeset.update(n_n for n_n in G.successors(nb) if n_n in G)
                        else:
                            nodeset.add(n)
                            if st.session_state.df is not None:
                                row = st.session_state.df[st.session_state.df["text"] == n]
                                if not row.empty:
                                    lbl = str(row.iloc[0]["label"])
                                    nodeset.add(lbl)
                                    
                    valid_nodes_for_subgraph = [x for x in nodeset if x in G.nodes()]
                    sub = G.subgraph(valid_nodes_for_subgraph).copy()
                    
                    if sub.number_of_nodes() == 0:
                        st.info("Subgraph is empty. No nodes found in the knowledge graph matching your query.")
                    else:
                        html = show_pyvis(sub, height=600)
                        st.components.v1.html(open(html, "r", encoding="utf-8").read(), height=600)
                        st.write(f"Subgraph size: **{len(sub.nodes())} nodes**, **{len(sub.edges())} edges**")

    # ---------------- Admin ----------------
    with tabs[6]:
        st.subheader("Admin Dashboard — Monitor pipelines, datasets & refine graph")

        admin_tabs = st.tabs(["📊 Pipelines", "📁 Dataset Viewer", "🔧 Graph Refiner"])

        with admin_tabs[0]:
            st.markdown("### Pipeline Status")
            pipeline_df = pd.DataFrame(st.session_state.pipeline_status.items(), columns=["Pipeline", "Status"])
            st.dataframe(pipeline_df)
            
            if st.button("Simulate Pipeline Update", key="update_pipeline_btn"):
                st.session_state.pipeline_status["ETL Pipeline"] = "Running" if st.session_state.pipeline_status["ETL Pipeline"] == "Idle" else "Idle"
                st.session_state.pipeline_status["Graph Updater"] = "Idle" if st.session_state.pipeline_status["Graph Updater"] == "Running" else "Running"
                # CORRECTED: Using st.rerun()
                st.rerun() 
                
        with admin_tabs[1]:
            st.markdown("### Dataset Details")
            if st.session_state.df is not None:
                st.write(f"Name: **{st.session_state.df_name}**")
                st.write(f"Total Rows: **{len(st.session_state.df)}**")
                st.write("Column Names:", ", ".join(st.session_state.df.columns))
                st.dataframe(st.session_state.df.describe())
            else:
                st.info("No dataset loaded.")

        with admin_tabs[2]:
            st.markdown("### Graph Node Merging (Refinement)")
            G = st.session_state.kg
            nodes = list(G.nodes())
            
            target_node = st.selectbox("Select **Target** Node (Node to keep)", nodes, key="merge_target")
            source_node = st.selectbox("Select **Source** Node (Node to remove, merge into Target)", nodes, key="merge_source")
            
            if st.button("Merge Nodes", key="execute_merge_btn"):
                success, msg = merge_nodes_in_graph(G, target_node, source_node)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)
            
            st.markdown("### Graph Edges List")
            if len(G.edges()) > 0:
                st.dataframe(list_edges_with_attrs(G).head(100))
            else:
                st.info("No edges in graph.")
                
    # ---------------- Feedback ----------------
    with tabs[7]:
        st.subheader("User Feedback")
        st.markdown(
            """
            <p style='padding: 10px; background-color: #f0f8ff; border-radius: 5px; color: #1e40af;'>
                We value your input! Help us improve the Mental Health Dashboard by sharing your experience.
            </p>
            """,
            unsafe_allow_html=True
        )
        
        # Use st.session_state.feedback_key to allow clearing the text area on submission
        current_feedback_key = st.session_state.feedback_key
        
        feedback_text = st.text_area("Your Feedback / Suggestions", 
                                     height=150, 
                                     key=f"user_feedback_input_{current_feedback_key}")
                                     
        feedback_type = st.selectbox("Feedback Type", 
                                     ["Bug Report", "Feature Request", "General Comment"], 
                                     key="feedback_type")

        if st.button("Submit Feedback", key="submit_feedback_btn"):
            if feedback_text.strip():
                st.session_state.feedback.append({
                    "user": st.session_state.current_user,
                    "type": feedback_type,
                    "text": feedback_text,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
                st.success("Thank you! Your feedback has been recorded. The form will reset now.")
                
                # CORRECTION: Increment the key to reset the text area, then rerun.
                st.session_state.feedback_key += 1
                st.rerun() 
            else:
                st.warning("Please enter your feedback before submitting.")
        
        # Display collected feedback (optional, for admin view)
        st.markdown("---")
        st.markdown("**Recent Feedback (Admin View)**")
        if st.session_state.feedback:
            st.dataframe(pd.DataFrame(list(reversed(st.session_state.feedback))).head(10))
        else:
            st.info("No feedback submitted yet.")


# ------------------ Main App Logic ------------------
if not st.session_state.auth:
    st.sidebar.title("Authentication")
    # Signup first, then Login
    auth_mode = st.sidebar.radio("Mode", ["Signup", "Login"], index=0, key="auth_mode_radio")
    
    if auth_mode == "Signup":
        signup_ui()
    else:
        login_ui()
else:
    # User is authenticated
    st.sidebar.success(f"Logged in as **{st.session_state.current_user}**")
    if st.sidebar.button("Logout", key="logout_btn"):
        st.session_state.auth = False
        st.session_state.current_user = None
        # CORRECTED: Using st.rerun()
        st.rerun()
    
    dashboard_ui()


