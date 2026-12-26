import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import urllib3
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 1. Page Config
st.set_page_config(page_title="AI Website Support & Sales Chatbot", page_icon="🌐", layout="wide")
st.title("🌐 AI Company Website Chatbot Builder")
st.caption("Enter any company website URL to train an instant AI Customer Support & Lead Qualification Bot.")

@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_embedder()

# 2. Sidebar: API Key & Website Crawler Input
with st.sidebar:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = ""

    if not api_key:
        st.header("⚙️ API Configuration")
        api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
        st.divider()

    st.header("🔗 Train on Website")
    website_url = st.text_input("Company Website URL", value="https://ogpeindia.com")
    max_pages = st.slider("Max Pages to Crawl", min_value=1, max_value=15, value=5)
    train_btn = st.button("🚀 Crawl & Train AI Chatbot", use_container_width=True)

# 3. Smart Website Scraper (Direct HTML + JS/Anti-Bot Fallback via Jina Reader)
def fetch_via_jina_fallback(url):
    try:
        jina_url = f"https://jina.ai{url}"
        res = requests.get(jina_url, timeout=15)
        if res.status_code == 200 and len(res.text.strip()) > 150:
            return res.text.strip()
    except Exception:
        pass
    return ""

def crawl_and_index(base_url, limit):
    if not base_url.startswith(("http://", "https://")):
        base_url = "https://" + base_url

    visited = set()
    to_visit = [base_url]
    domain = urlparse(base_url).netloc.replace("www.", "")
    chunks = []
    metadata = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9"
    }

    while to_visit and len(visited) < limit:
        url = to_visit.pop(0)
        if url in visited:
            continue
        try:
            res = requests.get(url, headers=headers, timeout=12, verify=False)
            visited.add(url)
            clean_text = ""
            title = url

            if res.status_code == 200:
                soup = BeautifulSoup(res.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                    tag.decompose()
                title = soup.title.string.strip() if soup.title and soup.title.string else url
                clean_text = " ".join(soup.get_text(separator=" ").split())

                for link in soup.find_all("a", href=True):
                    full_url = urljoin(url, link["href"]).split("#")[0]
                    if domain in urlparse(full_url).netloc and full_url not in visited:
                        if not full_url.endswith((".pdf", ".jpg", ".png", ".zip", ".avif", ".webp")):
                            to_visit.append(full_url)

            # Agar site ne bot block kiya ho ya JS-rendered ho (kam text mila ho), toh Jina Reader fallback chalayein
            if len(clean_text) < 200:
                clean_text = fetch_via_jina_fallback(url)

            if len(clean_text) > 100:
                chunk_size, overlap = 800, 150
                start = 0
                while start < len(clean_text):
                    chunk = clean_text[start:start + chunk_size]
                    chunks.append(chunk)
                    metadata.append({"url": url, "title": title, "text": chunk})
                    start += (chunk_size - overlap)

        except Exception:
            # Connection/SSL error par bhi Jina Reader fallback try karein
            fallback_text = fetch_via_jina_fallback(url)
            if len(fallback_text) > 100:
                visited.add(url)
                chunk_size, overlap = 800, 150
                start = 0
                while start < len(fallback_text):
                    chunk = fallback_text[start:start + chunk_size]
                    chunks.append(chunk)
                    metadata.append({"url": url, "title": url, "text": chunk})
                    start += (chunk_size - overlap)

    if not chunks:
        return None, None, 0, 0

    embeddings = embed_model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings, dtype='float32'))
    return index, metadata, len(visited), len(chunks)

if train_btn:
    with st.spinner(f"Crawling {website_url} & building AI knowledge base..."):
        idx, meta, pages_count, chunks_count = crawl_and_index(website_url.strip(), max_pages)
        if idx is not None:
            st.session_state.web_index = idx
            st.session_state.web_metadata = meta
            st.session_state.trained_site = website_url.strip()
            st.session_state.web_messages = []
            st.sidebar.success(f"✅ Trained on {pages_count} page(s) ({chunks_count} chunks)!")
        else:
            st.sidebar.error("❌ Could not extract content from this URL. Check the link and try again.")

# 4. Tabs: Live AI Chatbot & Website Embed Widget Code
tab1, tab2 = st.tabs(["💬 Live Website AI Chatbot", "🧩 Embed on Company Website"])

with tab1:
    if "trained_site" in st.session_state:
        st.info(f"🤖 Bot Active for: **{st.session_state.trained_site}** — Ask about services, products, projects, or office locations!")

    if "web_messages" not in st.session_state:
        st.session_state.web_messages = []

    for msg in st.session_state.web_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg:
                with st.expander("🔗 Reference Webpage(s)"):
                    for s in msg["sources"]:
                        st.markdown(f"- **{s['title']}**: {s['url']}")

    if prompt := st.chat_input("Ask anything about the company website..."):
        if not api_key:
            st.error("⚠️ Please configure your Groq API Key first.")
        elif "web_index" not in st.session_state:
            st.warning("⚠️ Click '🚀 Crawl & Train AI Chatbot' in the left sidebar first!")
        else:
            st.session_state.web_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    q_vec = embed_model.encode([prompt])
                    _, indices = st.session_state.web_index.search(np.array(q_vec, dtype='float32'), k=4)
                    retrieved = [st.session_state.web_metadata[i] for i in indices[0]]
                    context = "\n\n".join([f"[Source: {r['url']}]: {r['text']}" for r in retrieved])

                    sys_prompt = """You are a friendly, helpful AI Website Customer Support & Sales Assistant for this company.
Answer visitor questions strictly using ONLY the provided website content.
- Keep answers concise, polite, and accurate.
- Mention relevant services, products, projects, or contact details when helpful.
- If something is not on the website, politely suggest contacting the company team directly."""

                    try:
                        client = Groq(api_key=api_key.strip())
                        preferred = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
                        avail = [m.id for m in client.models.list().data]
                        model_name = next((m for m in preferred if m in avail), avail[0])

                        res = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": f"Website Content:\n{context}\n\nVisitor Question: {prompt}"}
                            ],
                            temperature=0.2
                        )
                        reply = res.choices[0].message.content
                    except Exception as e:
                        st.error(f"⚠️ AI Error: {str(e)}")
                        st.stop()

                    st.markdown(reply)
                    unique_sources = list({r["url"]: r for r in retrieved}.values())
                    with st.expander("🔗 Reference Webpage(s)"):
                        for s in unique_sources:
                            st.markdown(f"- **{s['title']}**: {s['url']}")

                    st.session_state.web_messages.append({
                        "role": "assistant",
                        "content": reply,
                        "sources": unique_sources
                    })

with tab2:
    st.subheader("How Companies Embed This Chatbot on Their Website")
    st.write("Once deployed on Streamlit Cloud, any company (WordPress, Shopify, Framer, HTML) can add a floating AI Chat Bubble to their site by pasting this snippet before `</body>`:")
    embed_code = """<!-- Floating AI Website Chatbot Widget -->
<iframe 
  src="https://streamlit.app" 
  style="position: fixed; bottom: 20px; right: 20px; width: 380px; height: 550px; border: none; border-radius: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.2); z-index: 9999;"
  title="AI Support Assistant">
</iframe>"""
    st.code(embed_code, language="html")
