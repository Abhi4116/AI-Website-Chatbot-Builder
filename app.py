import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

st.set_page_config(page_title="Abhishek Industries AI Support Assistant", page_icon="💬", layout="centered")

st.markdown("""
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {padding-top: 1rem; padding-bottom: 1rem; padding-left: 1rem; padding-right: 1rem;}
    </style>
""", unsafe_allow_html=True)

st.markdown("### 💬 Abhishek Industries AI Assistant")
st.caption("Hi! Ask me anything about our EPC services, CAD automation, projects, or contact details.")

COMPANY_DATA = [
    "Abhishek Industries provides end-to-end EPC (Engineering, Procurement, and Construction) solutions, Oil & Gas piping, storage tanks, and industrial automation services.",
    "Our core expertise includes Process Engineering, P&ID drafting, CAD Automation, Mechanical & Piping Design, Civil & Structural works, and Instrumentation.",
    "We execute turnkey projects for major energy, manufacturing, and infrastructure organizations across India.",
    "For project inquiries, tender collaborations, or vendor registration, visitors can contact our engineering desk via the Contact Us page or email support@abhishekindustries.com.",
    "Our quality assurance follows strict API, ASME, and ISO safety standards with complete QAP and inspection documentation."
]

@st.cache_resource
def setup_bot():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(COMPANY_DATA)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings, dtype='float32'))
    return model, index

embed_model, index = setup_bot()

try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hello! 👋 Welcome to Abhishek Industries. How can I help you today?"}
    ]

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Type your message here..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("API key not configured in Secrets.")
            st.stop()

        q_vec = embed_model.encode([prompt])
        _, indices = index.search(np.array(q_vec, dtype='float32'), k=3)
        context = "\n".join([COMPANY_DATA[i] for i in indices[0]])

        client = Groq(api_key=api_key.strip())
        preferred = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
        avail = [m.id for m in client.models.list().data]
        model_name = next((m for m in preferred if m in avail), avail[0])

        res = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are Abhishek Industries' polite, concise website support chatbot. Answer strictly from the provided company info in 2-3 short sentences."},
                {"role": "user", "content": f"Company Info:\n{context}\n\nVisitor Question: {prompt}"}
            ],
            temperature=0.2
        )
        reply = res.choices[0].message.content
        st.markdown(reply)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
