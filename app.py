
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import asyncio
import nest_asyncio
nest_asyncio.apply()
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())
from langchain_google_genai import  GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
load_dotenv()

# -------------------- UI SETTINGS --------------------
st.set_page_config(page_title="DocBot", page_icon="AskBot.png", layout="wide")

st.markdown(
    """
    <style>
        .main {
            background-color: #F8F9FB;
        }
        .stTextInput>div>div>input {
            border-radius: 12px;
            border: 1px solid #4CAF50;
            padding: 10px;
        }
        .chat-bubble {
            padding: 10px 15px;
            border-radius: 15px;
            margin-bottom: 10px;
            max-width: 75%;
            font-size: 16px;
        }
        .user-msg {
            background-color: #FAF8F6;
            text-align: right;
            margin-left: auto;
        }
        .bot-msg {
            background-color: #F1F0F0;
            text-align: left;
            margin-right: auto;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- SIDEBAR --------------------
st.sidebar.title("📄 Upload the PDF Here...")

uploaded_file = st.sidebar.file_uploader("Upload a PDF file", type=["pdf"])

if st.sidebar.button("Clear Chat"):
    st.session_state["chat_history"] = []
    st.session_state["retriever"] = None


# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "retriever" not in st.session_state:
    st.session_state["retriever"] = None

# -------------------- DOCUMENT PROCESSING --------------------
@st.cache_resource(show_spinner=True)
def load_vectorstore(pdf_file):
    loader = PyPDFLoader(pdf_file)    
    data = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

    docs = text_splitter.split_documents(data)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    vectorstore = Chroma.from_documents(docs, embeddings )

    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})

if uploaded_file and st.sidebar.button("Upload PDF"):
    with st.spinner("📚 Processing PDF..."):
        pdf_path = f"temp_{uploaded_file.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state["retriever"] = load_vectorstore(pdf_path)
    st.sidebar.success(f"✅ PDF Processed: {uploaded_file.name}")

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash",temperature=0.3, max_tokens=500)

# -------------------- PROMPT --------------------
system_prompt =(
    """You are an assistant for question-answering tasks
    use the following pieces of retrieved context to answer
    the question. If you don't know the answer say that you
    don't know. use three sentences maximum and keep the answer
    as concise as possible.
    \n\n
    {context}
    """
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
         ("human", "{input}")
    ]
)

# -------------------- APP HEADER --------------------
col1, col2 = st.columns([1, 8])  # adjust ratio for spacing

with col1:
    st.image("PDF.gif", width=100)

with col2:
    st.markdown("<h1 style='margin-top:10px;'>DocBot – Ask Me About Your PDF</h1>", unsafe_allow_html=True)
st.write("Ask any question about the loaded documents and get instant answers!")

# Display chat history
for msg in st.session_state["chat_history"]:
        role, text = msg["role"], msg["content"]
        css_class = "user-msg" if role == "user" else "bot-msg"
        st.markdown(f"<div class='chat-bubble {css_class}'>{text}</div>", unsafe_allow_html=True)

# -------------------- QUERY INPUT --------------------
query = st.chat_input("💬 Type your question here:")

if query:
        # Add user message to session
        st.session_state["chat_history"].append({"role": "user", "content": query})
        st.markdown(f"<div class='chat-bubble user-msg'>{query}</div>", unsafe_allow_html=True)

        with st.spinner("🤔 Thinking..."):
         question_answer_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
         rag_chain = create_retrieval_chain(st.session_state["retriever"], question_answer_chain)
         response = rag_chain.invoke({"input": query})

         # Add bot response
        answer = response["answer"]
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})
        st.markdown(f"<div class='chat-bubble bot-msg'>{answer}</div>", unsafe_allow_html=True)    