import config
import os
import json
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools import DuckDuckGoSearchResults


# API KEYS
os.environ["GOOGLE_API_KEY"] = " API KEY OF GEMINI "
os.environ["GROQ_API_KEY"] = " API KEY OF GORQ"

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# State Management
global_rag_chain = None
semantic_cache = []

# FRONTEND 

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Context-Aware Question Answering using Retrieval-Augmented Techniques</title>
    <style>
        :root { --primary: #1a73e8; --bg: #f8f9fa; --text: #202124; }
        body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); padding: 20px; margin:0; }
        .container { max-width: 1000px; margin: auto; background: white; padding: 40px; border-radius: 20px; box-shadow: 0 10px 40px rgba(0,0,0,0.08); }
        .chat-box { height: 500px; overflow-y: auto; display: flex; flex-direction: column; gap: 20px; border-bottom: 1px solid #eee; padding-bottom: 20px; }
        .message { padding: 16px; border-radius: 12px; max-width: 85%; line-height: 1.6; }
        .user-msg { background: var(--primary); color: white; align-self: flex-end; }
        .bot-msg { background: #fff; border: 1px solid #eee; align-self: flex-start; white-space: pre-wrap; }
        .source-tag { display: inline-block; background: #e8f0fe; color: #1a73e8; font-size: 11px; padding: 2px 8px; border-radius: 4px; margin-top: 5px; text-decoration: none; font-weight: bold; }
        .input-area { margin-top: 25px; display: flex; gap: 12px; }
        input[type="text"] { flex: 1; padding: 15px; border: 2px solid #eee; border-radius: 10px; font-size: 16px; outline: none; }
        button { padding: 12px 25px; border-radius: 10px; cursor: pointer; border: none; font-weight: bold; }
        .btn-main { background: var(--primary); color: white; }
    </style>
</head>
<body>
    <div class="container">
        <h2 style="text-align:center;">Context-Aware Question Answering using Retrieval-Augmented Techniques <span style="color:var(--primary)"></span></h2>
        <div style="text-align:center; margin-bottom: 20px;">
            <button onclick="resetApp()" style="background:#ea4335; color:white;">Clear Cache</button>
            <input type="file" id="pdfFile" accept=".pdf" style="margin-left: 20px;">
            <button onclick="uploadPDF()" style="background:#34a853; color:white;">Upload PDF</button>
        </div>
        <div class="chat-box" id="chatBox"></div>
        <div class="input-area">
            <input type="text" id="question" placeholder="Ask a question and see the sources...">
            <button class="btn-main" onclick="askQuestion()">Send</button>
        </div>
    </div>
    <script>
        async function uploadPDF() {
            const fileInput = document.getElementById('pdfFile');
            const formData = new FormData();
            formData.append("file", fileInput.files[0]);
            const res = await fetch("/upload", { method: "POST", body: formData });
            if (res.ok) alert("PDF uploaded!");
        }
        async function resetApp() { await fetch("/reset", { method: "POST" }); location.reload(); }
        async function askQuestion() {
            const input = document.getElementById('question');
            const chat = document.getElementById('chatBox');
            const q = input.value;
            if(!q) return;
            chat.innerHTML += `<div class="message user-msg">${q}</div>`;
            input.value = "";
            const response = await fetch("/ask", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({question: q})
            });
            const data = await response.json();
            chat.innerHTML += `<div class="message bot-msg">${data.answer}</div>`;
            chat.scrollTop = chat.scrollHeight;
        }
    </script>
</body>
</html>
"""

# BACKEND 

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload_file():
    global global_rag_chain
    file = request.files.get('file')
    if file:
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)
        loader = PyPDFLoader(path)
        splits = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150).split_documents(loader.load())
        vectorstore = FAISS.from_documents(splits, GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
        llm = ChatGroq(model="llama-3.1-8b-instant")
        prompt = ChatPromptTemplate.from_template("Document Context: {context}\\nQuestion: {question}\\nAnswer:")
        global_rag_chain = (
            {"context": vectorstore.as_retriever() | (lambda docs: "\\n".join(d.page_content for d in docs)), "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )
        return jsonify({"status": "success"})

@app.route('/reset', methods=['POST'])
def reset_app():
    global global_rag_chain, semantic_cache
    global_rag_chain = None
    semantic_cache = []
    return jsonify({"status": "cleared"})

@app.route('/ask', methods=['POST'])
def ask():
    global semantic_cache
    q = request.json.get("question")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        if global_rag_chain:
            ans = global_rag_chain.invoke(q)
        else:
            
            search_tool = DuckDuckGoSearchResults()
            
            # 1.Forcing DuckDuckGo to look for recent news
            current_year = datetime.now().strftime("%Y")
            optimized_query = f"{q} {current_year}" 
            
            # Fetch structured results using the optimized query
            raw_results = search_tool.invoke(optimized_query)
            
            # Format history
            history = "\n".join([f"Q: {i['q']}\nA: {i['a'][:150]}..." for i in semantic_cache[-2:]])
            
            llm = ChatGroq(model="llama-3.1-8b-instant")
            
            synthesis_prompt = f"""
            CURRENT TIME: {now}
            CACHE: {history}
            RAW_SEARCH_RESULTS: {raw_results}
            
            USER_QUERY: {q}
            
            TASK: 
            1. Synthesize a comprehensive answer using the RAW_SEARCH_RESULTS.
            2. CRITICAL TEMPORAL CHECK: Compare the events in the search results against the CURRENT TIME. You MUST report the most recent events (e.g., events from {current_year}). Do NOT hallucinate past years (like 2023 or 2024) as current events.
            3. At the very end of your response, create a section titled "### VERIFIED SOURCES".
            4. Extract the links from the RAW_SEARCH_RESULTS and list them clearly.
            5. Make the tone professional and expert-level.
            6. DO NOT mention your internal processing (like RAW_SEARCH_RESULTS).
            7. Provide maximum possible information without being redundant.
            """
            
            ans = llm.invoke(synthesis_prompt).content
            semantic_cache.append({"q": q, "a": ans})
            if len(semantic_cache) > 5: semantic_cache.pop(0)

        return jsonify({"answer": ans})
    except Exception as e:
        return jsonify({"answer": f"Agent Error: {str(e)}"})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False, threaded=True)