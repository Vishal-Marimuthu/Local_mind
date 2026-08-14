import customtkinter as ctk
from tkinter import messagebox, filedialog
import os
import shutil
import threading
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

DATA_PATH = "data"
DB_PATH = "vector_db"

def load_documents():
    documents = []
    if not os.path.exists(DATA_PATH):
        return documents
    for file in os.listdir(DATA_PATH):
        path = os.path.join(DATA_PATH, file)
        if file.endswith(".txt"):
            documents.extend(TextLoader(path, encoding="utf-8").load())
        elif file.endswith(".pdf"):
            documents.extend(PyPDFLoader(path).load())
    return documents

def get_vector_db():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    if not os.path.exists(DB_PATH):
        docs = load_documents()
        if not docs:
            return None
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
        self.root.title("🎓 Local Mind")
        self.root.geometry("800x600")
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.llm = Ollama(model="gemma3:latest")
        self.db = None

        # Main Layout
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # Chat area
        self.chat_area = ctk.CTkTextbox(root, font=("Inter", 14), wrap="word")
        self.chat_area.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="nsew")
        self.chat_area.configure(state="disabled")

        # Input Frame
        self.input_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.input_frame.grid(row=1, column=0, padx=20, pady=(0, 5), sticky="ew")
        self.input_frame.grid_columnconfigure(1, weight=1)

        # Upload Button
        self.upload_btn = ctk.CTkButton(
            self.input_frame, 
            text="📂 Upload", 
            width=80,
            command=self.upload_file
        )
        self.upload_btn.grid(row=0, column=0, padx=(0, 10))

        # Input box
        self.input_box = ctk.CTkEntry(
            self.input_frame, 
            placeholder_text="Message Local Mind...", 
            font=("Inter", 14)
        )
        self.input_box.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self.input_box.bind("<Return>", self.send_message)

        # Send button
        self.send_btn = ctk.CTkButton(
            self.input_frame, 
            text="Send", 
            width=80,
            command=self.send_message
        )
        self.send_btn.grid(row=0, column=2)

        # Settings Frame (Bottom)
        self.settings_frame = ctk.CTkFrame(root, fg_color="transparent")
        self.settings_frame.grid(row=2, column=0, padx=20, pady=(0, 20), sticky="ew")

        # Study mode toggle
        self.study_mode = ctk.BooleanVar()
        self.study_switch = ctk.CTkSwitch(
            self.settings_frame,
            text="📚 Study Mode (Answer from uploaded files only)",
            variable=self.study_mode,
            command=self.toggle_study_mode,
            font=("Inter", 12)
        )
        self.study_switch.grid(row=0, column=0, sticky="w")

        self.write_bot("Hello! I'm your personal study assistant 👋")

    def toggle_study_mode(self):
        if self.study_mode.get():
            self.write_bot("📚 Study Mode enabled. Loading notes in background...")
            self.study_switch.configure(state="disabled")
            
            def load_db_thread():
                try:
                    self.db = get_vector_db()
                    if self.db:
                        chunk_count = self.db._collection.count()
                        self.root.after(0, self.write_bot, f"📄 Loaded {chunk_count} document chunks.")
                        self.root.after(0, self.write_bot, "Notes loaded. Ask questions from your files.")
                    else:
                        self.root.after(0, self.write_bot, "No notes found! Please upload files first.")
                        self.root.after(0, lambda: self.study_mode.set(False))
                except Exception as e:
                    self.root.after(0, self.write_bot, f"Error loading database: {str(e)}")
                    self.root.after(0, lambda: self.study_mode.set(False))
                finally:
                    self.root.after(0, lambda: self.study_switch.configure(state="normal"))
            
            threading.Thread(target=load_db_thread, daemon=True).start()
        else:
            self.db = None
            self.write_bot("🤖 Assistant Mode enabled. Ask me anything.")

    def write_user(self, text):
        self.chat_area.configure(state="normal")
        self.chat_area.insert("end", f"\nYou: {text}\n")
        self.chat_area.configure(state="disabled")
        self.chat_area.yview("end")

    def write_bot(self, text):
        self.chat_area.configure(state="normal")
        self.chat_area.insert("end", f"\nLocal Mind: {text}\n")
        self.chat_area.configure(state="disabled")
        self.chat_area.yview("end")

    def upload_file(self):
        try:
            file_paths = filedialog.askopenfilenames(
                parent=self.root,
                title="Select PDF or TXT files",
                filetypes=[("PDF files", "*.pdf"), ("Text files", "*.txt")]
            )
            if not file_paths:
                return

            if not os.path.exists(DATA_PATH):
                os.makedirs(DATA_PATH)

            uploaded_names = []
            for file_path in file_paths:
                filename = os.path.basename(file_path)
                dest_path = os.path.join(DATA_PATH, filename)
                shutil.copy(file_path, dest_path)
                uploaded_names.append(filename)

            # Reset vector DB so it reloads new files
            self.db = None
            if os.path.exists(DB_PATH):
                try:
                    shutil.rmtree(DB_PATH)
                except PermissionError:
                    self.write_bot("⚠️ Cannot reset database because it's in use. Please turn off Study Mode and try again.")
                    return
            
            if len(uploaded_names) == 1:
                self.write_bot(f"📄 File '{uploaded_names[0]}' uploaded successfully.")
            else:
                self.write_bot(f"📄 {len(uploaded_names)} files uploaded successfully.")
                
            self.write_bot("Turn ON Study Mode to load the new files.")
        except Exception as e:
            self.write_bot(f"❌ Upload failed: {str(e)}")

    def send_message(self, event=None):
        user_text = self.input_box.get().strip()
        if not user_text:
            return

        self.input_box.delete(0, "end")
        self.write_user(user_text)

        # Disable input while processing to prevent spamming
        self.input_box.configure(state="disabled")
        self.send_btn.configure(state="disabled")

        def generate_response():
            try:
                if self.study_mode.get():
                    if not self.db:
                        # The background thread is still building the database!
                        self.root.after(0, self.write_bot, "⏳ Still loading your notes in the background... Please wait until you see the 'Notes loaded' message!")
                        return
                        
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
                    SYSTEM_PROMPT = """You are Local Mind, a highly efficient, private, and locally-hosted AI assistant. 
Answer the user's question directly and concisely. 
Do not use long introductory or concluding paragraphs. 
Emphasize that you process everything securely on the user's local device without internet access. Be direct and professional."""
                    
                    prompt = f"{SYSTEM_PROMPT}\n\nUser: {user_text}\nLocal Mind:"

                response = self.llm.invoke(prompt)
                
                # Safely update GUI from main thread
                self.root.after(0, self.write_bot, response)
            except Exception as e:
                self.root.after(0, self.write_bot, f"An error occurred: {str(e)}")
            finally:
                # Re-enable input
                self.root.after(0, lambda: self.input_box.configure(state="normal"))
                self.root.after(0, lambda: self.send_btn.configure(state="normal"))
                self.root.after(0, lambda: self.input_box.focus())

        # Start the generation in a background thread so the UI doesn't freeze
        threading.Thread(target=generate_response, daemon=True).start()

# ---------- RUN APP ----------

if __name__ == "__main__":
    root = ctk.CTk()
    app = StudyAssistantApp(root)
    root.mainloop()