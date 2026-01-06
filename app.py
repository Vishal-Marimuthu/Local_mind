import tkinter as tk
from tkinter import messagebox
import os
from tkinter import scrolledtext
from langchain_community.document_loaders import TextLoader ,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from tkinter import filedialog
import shutil
DATA_PATH = "data"
DB_PATH = "vector_db"
def load_documents():
    documents = []
    for file in os.listdir(DATA_PATH):
        path = os.path.join(DATA_PATH, file)
        if file.endswith(".txt"):
            documents.extend(TextLoader(path, encoding="utf-8").load())
        elif file.endswith(".pdf"):
            documents.extend(PyPDFLoader(path).load())
    return documents


def get_vector_db():
    embeddings = OllamaEmbeddings(model="gemma3:latest")

    if not os.path.exists(DB_PATH):
        docs = load_documents()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=100
        )
        chunks = splitter.split_documents(docs)
        db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_PATH)
        db.persist()
        return db
    else:
        return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)


# ---------- GUI APP ----------

class StudyAssistantApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎓 Personal Study Assistant")
        self.root.geometry("750x550")

        self.llm = Ollama(model="gemma3:latest")
        self.db = None

        # Chat area
        self.chat_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Arial", 11))
        self.chat_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        self.chat_area.config(state=tk.DISABLED)

        # Study mode toggle
        self.study_mode = tk.BooleanVar()
        self.study_checkbox = tk.Checkbutton(
            root,
            text="📚 Study Mode (Answer from uploaded files only)",
            variable=self.study_mode,
            command=self.toggle_study_mode
        )
        self.study_checkbox.pack(pady=5)

        # Input area
        self.input_box = tk.Entry(root, font=("Arial", 12))
        self.input_box.pack(fill=tk.X, padx=10, pady=5)
        self.input_box.bind("<Return>", self.send_message)

        # Send button
        self.send_btn = tk.Button(root, text="Send", command=self.send_message)
        self.send_btn.pack(pady=5)

        self.write_bot("Hello! I'm your personal study assistant 👋")
        
        self.upload_btn = tk.Button(
        root,
            text="📂 Upload PDF / TXT",
            command=self.upload_file
        )
        self.upload_btn.pack(pady=5)

    def toggle_study_mode(self):
        if self.study_mode.get():
            self.write_bot("📚 Study Mode enabled. Loading notes...")
            self.db = get_vector_db()
            chunk_count = self.db._collection.count()
            self.write_bot(f"📄 Loaded {chunk_count} document chunks.")
            self.write_bot("Notes loaded. Ask questions from your files.")
        else:
            self.db = None
            self.write_bot("🤖 Assistant Mode enabled. Ask me anything.")


    def write_user(self, text):
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.insert(tk.END, f"\nYou: {text}\n")
        self.chat_area.config(state=tk.DISABLED)
        self.chat_area.yview(tk.END)

    def write_bot(self, text):
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.insert(tk.END, f"\nAssistant: {text}\n")
        self.chat_area.config(state=tk.DISABLED)
        self.chat_area.yview(tk.END)
    def upload_file(self):
        file_path = filedialog.askopenfilename(
            title="Select PDF or TXT file",
            filetypes=[("PDF files", "*.pdf"), ("Text files", "*.txt")]
        )
        if not file_path:
            return

        filename = os.path.basename(file_path)
        dest_path = os.path.join(DATA_PATH, filename)

        if not os.path.exists(DATA_PATH):
            os.makedirs(DATA_PATH)
        shutil.copy(file_path, dest_path)
         # Reset vector DB so it reloads new files
        if os.path.exists(DB_PATH):
            shutil.rmtree(DB_PATH)

        self.db = None
        self.write_bot(f"📄 File '{filename}' uploaded successfully.")
        self.write_bot("Turn ON Study Mode to load this file.")


    def send_message(self, event=None):
        user_text = self.input_box.get().strip()
        if not user_text:
            return

        self.input_box.delete(0, tk.END)
        self.write_user(user_text)

        if self.study_mode.get() and self.db:
            docs = self.db.similarity_search(user_text, k=4)
            context = "\n\n".join([d.page_content for d in docs])

            prompt = f"""
    
Answer ONLY from the content below.
If not found, say "Not found in my notes".

CONTENT:
{context}

QUESTION:
{user_text}
"""
        else:
            prompt = user_text

        response = self.llm.invoke(prompt)
        self.write_bot(response)


# ---------- RUN APP ----------

if __name__ == "__main__":
    root = tk.Tk()
    app = StudyAssistantApp(root)
    root.mainloop()