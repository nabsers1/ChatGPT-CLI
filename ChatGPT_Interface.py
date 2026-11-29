from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
from datetime import datetime
import os
import PyPDF2
import docx
import csv
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
import pypandoc
import textwrap

#MY BAE UKSVS PIN IS 746244


class FileHandler:
    @staticmethod
    def read_files(file_path: str) -> str:
        """Read text from TXT, PDF, or DOCX files."""
        if file_path.endswith(".pdf"):
            return FileHandler._read_pdf(file_path)
        elif file_path.endswith(".docx"):
            return FileHandler._read_docx(file_path)
        elif file_path.endswith(".csv"):
            return FileHandler._read_csv(file_path)
        else:
            return FileHandler._read_any(file_path)

    @staticmethod
    def _read_any(file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            fname, ext = os.path.splitext(file_path)
            print(f"Error reading {ext} file {file_path}: {e}")
            return ""
    @staticmethod
    def _read_csv(file_path: str) -> str:
        try:
            with open(file_path, 'r') as file:
                reader = csv.reader(file)
                return "\n".join(row for row in reader)
        except Exception as e:
            print(f"Error reading CSV file {file_path}: {e}")

    @staticmethod
    def _read_pdf(file_path: str) -> str:
        try:
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"Error reading PDF file {file_path}: {e}")
            return ""

    @staticmethod
    def _read_docx(file_path: str) -> str:
        try:
            with open(file_path, "rb") as f:
                doc = docx.Document(f)
                return "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            print(f"Error reading DOCX file {file_path}: {e}")
            return ""

    @staticmethod
    def collect_files_in_dir(dir_path):

        collected_files = []

        for dirpath,dirnames,filenames in os.walk(dir_path):
            for f in filenames:
                fp = os.path.join(dirpath,f)
                if f.startswith("~$") or f.startswith("."):
                    continue
                if os.path.isfile(fp):
                    try:
                        collected_files.append(fp)
                    except FileNotFoundError:
                        print(f"Error finding file {fp}")
                        return ""
        return collected_files



class ChatGPTAPIClient:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key)
        self.SAVE_DIR = "conversations"
        self.model = "gpt-6-astra"
        self.temperature = 1
        self.resp_count = 0
        self.resp_id = ""
        self.conv_id = ""
        self.current_file = None
        self.messages = [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": "You are a helpful assistant."}],
            }
        ]

    def save_conversation(self,response_id,conv_id,first_input):
        os.makedirs(self.SAVE_DIR,exist_ok=True)

        if self.current_file and os.path.exists(self.current_file):
            filename = self.current_file
            print(f"Updating existing conversation: {self.current_file}")
        else:
            time_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"{self.SAVE_DIR}/resp_{time_stamp}"
            print(f"Creating new conversation: {filename}")

        data = {

            "response_id" : response_id,
            "conversation_id" : conv_id,
            "first_input" : first_input,
            "conversation" : self.messages
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data,f,indent=2)
        print(f"Conversation saved to {filename}")


    def create_file(self, file_path):
        with open(file_path, "rb") as file_content:
            result = self.client.files.create(
                file=file_content,
                purpose= "user_data",  # "user_data" if file_path.endswith(".pdf") else
            )
        print(f"Uploaded {file_path} → {result.id}")
        return result.id

    def read_img(self, img_paths, prompt=None):
        """Return a single message dict for image input."""
        contents = [{"type": "input_text", "text": prompt or "Please analyse this image:"}]
        for path in img_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            contents.append({"type": "input_image", "file_id": self.create_file(path)})
        return {"role": "user", "content": contents}

    def read_files(self, file_paths, prompt=None):
        """Return a single message dict for file input."""
        contents = [{"type": "input_text", "text": prompt or "Please analyse this file:"}]
        for path in file_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            if path.lower().endswith(".pdf"):
                contents.append({"type": "input_file", "file_id": self.create_file(path)})
            else:
                text = FileHandler.read_files(path)
                contents.append({"type": "input_text", "text": f"--- Content from {os.path.basename(path)} ---\n{text}"})
                print(f"Uploaded {path}")
        return {"role": "user", "content": contents}
    
    def read_dirs(self,dir_paths,prompt=None):
        all_files = []

        for dir in dir_paths:
            if not os.path.exists(dir):
                print(f"Directory not found: {dir}")
                continue
            files = FileHandler.collect_files_in_dir(dir)
            if not files:
                print(f"No files found in {dir}")
                return ""
            else:
                all_files.extend(files)

        if not all_files:
            print("No files found in any directory")
            return ""

        contents = [{"type": "input_text", "text":prompt or "Please analyse all these files"}]
        for path in all_files:
            ext = os.path.splitext(path)[1].lower()
            try:
                if ext in [".pdf"]:
                    contents.append({"type": "input_file","file_id": self.create_file(path)})
                if ext in [".jpg",".jpeg",".png",".bmp",".webp"]:
                    contents.append({"type": "input_image","file_id": self.create_file(path)})
                else:
                    text = FileHandler.read_files(path)
                    contents.append({"type": "input_text", "text": f"--- Content from {os.path.basename(path)} ---\n{text}"})
            except Exception as e:
                print(f"Error processing path: {path}")

        return {"role": "user", "content": contents}



    def add_message(self, content):
        """Add a message dict directly to messages."""
        self.messages.append(content)

    def add_file(self, paths, prompt=None):
        msg = self.read_files(paths, prompt)
        self.add_message(msg)

    def add_image(self, paths, prompt=None):
        msg = self.read_img(paths, prompt)
        self.add_message(msg)

    def add_dir(self,paths,prompt=None):
        msg = self.read_dirs(paths,prompt)
        self.add_message(msg)

    def list_conversations(self):
        if not os.path.exists(self.SAVE_DIR):
            return "No conversations folder found"
        files = sorted(os.listdir(self.SAVE_DIR), reverse=True)
        if not files:
            return "No conversations saved yet"

        print("Saved conversations:")

        for i,file in enumerate(files):
            try:
                with open(os.path.join(self.SAVE_DIR,file), "r", encoding="utf-8") as f:
                    data = json.load(f)
                    print(f"{i+1}. {file}: \"{data["first_input"][:100]}\"")
            except Exception:
                continue
            print()
        return ""

    def load_conversations(self,ident):
        if not os.path.exists(self.SAVE_DIR):
            return "No conversations folder found"
        files = sorted(os.listdir(self.SAVE_DIR), reverse=True)
        if ident == "last":
            file_path = os.path.join(self.SAVE_DIR, files[0])
        else:
            for file in files:
                if ident in files:
                    file_path = os.path.join(self.SAVE_DIR,file)
                    break

        if not file_path:
            return f"No conversation found with {ident}"

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.messages = data["conversation"]
            self.conv_id = data["conversation_id"]
            self.resp_id = data["response_id"]
            self.current_file = file_path
            print(f"Conversation: {self.conv_id} loaded")

        return f"Conversation: {file_path} loaded and continuing"

    def _get_nth_key(self,dictionary, n=0):
        if n < 0:
            n += len(dictionary)
        for i, key in enumerate(dictionary.keys()):
            if i == n:
                return key
        raise IndexError("dictionary index out of range")

    def _write_block(self,textObject,text,max_chars=90):
        wrapper = textwrap.TextWrapper(width=max_chars)
        for para in text.splitlines():
            for wrapped_line in wrapper.wrap(para):
                textObject.textLine(wrapped_line)
            textObject.textLine("")

    def download_reply(self, doctype="txt", length="last"):
        selected = []
        replies = []
        current_question = None

        for msg in self.messages:
            if msg["role"] == "user":
                current_question = msg["content"][0]["text"]
            elif msg["role"] == "assistant" and current_question:
                answer = msg["content"][0]["text"]
                replies.append((current_question, answer))
                current_question = None

        if not replies:
            print("No replies available to download")
            return

        if isinstance(length, str):
            length = length.lower()
            if length == "last":
                selected = replies[-1:]
            elif length == "all":
                selected = replies
            else:
                try:
                    length = int(length)
                except ValueError:
                    print("Invalid length argument, returning all replies")
                    selected = replies

        if isinstance(length,int):
            if length > len(replies):
                print("Error: requesting more replies than exist, returning all replies")
                selected = replies
            else:
                selected = replies[:int(length)]


        time_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        header = f"Saved Conversation — {time_stamp}\n\n"
        export_text = header

        for i, (q, a) in enumerate(selected, start=1):
            export_text += f"---\n\nQ{i}: {q}\n\nGPT Answer:\n{a}\n\n"

        os.makedirs("downloads", exist_ok=True)
        filename = os.path.join("downloads", f"reply_{time_stamp}.{doctype.lower()}")

        try:
            if doctype.lower() == "txt":
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(export_text)

            elif doctype.lower() == "docx":
                from docx import Document
                doc = Document()
                doc.add_heading("Saved Conversation", level=0)
                for i, (q, a) in enumerate(selected, start=1):
                    doc.add_heading(f"Q{i}:", level=1)
                    doc.add_paragraph(q)
                    doc.add_heading("GPT Answer:", level=2)
                    doc.add_paragraph(a)
                doc.save(filename)

            elif doctype.lower() == "pdf":
                c = canvas.Canvas(filename, pagesize=A4)
                width, height = A4
                margin = inch
                textObject = c.beginText(margin, height - margin)
                textObject.setFont("Helvetica", 11)

                def write_block(text):
                    wrapper = textwrap.TextWrapper(width=90)
                    for para in text.splitlines():
                        for line in wrapper.wrap(para):
                            textObject.textLine(line)
                        textObject.textLine("")

                textObject.textLine("Saved Conversation")
                textObject.textLine("")

                for i, (q, a) in enumerate(selected, start=1):
                    textObject.textLine(f"Q{i}: {q}")
                    write_block(f"GPT Answer: {a}")
                    textObject.textLine("")

                c.drawText(textObject)
                c.save()

            else:
                print(f"Unsupported file type: {doctype}")
                return

            print(f"Conversation saved to {filename}")

        except Exception as e:
            print(f"Error saving conversation: {e}")

    def get_resp(self):
        """Send the current conversation to the API and get a response."""
        latest_msg = [self.messages[-1]]
        if not self.conv_id:
            conversation = self.client.conversations.create()
            self.conv_id = conversation.id
            print(f"New conversation started: {self.conv_id}")
        response = self.client.responses.create(
            model=self.model,
            tools=[{"type": "web_search"}],
            input=latest_msg, # if self.resp_id else self.messages,
            conversation = self.conv_id,
            temperature=self.temperature,
        )
        print(f"Response generated by {response.model}")
        self.resp_count += 1
        self.resp_id = response.id
        reply = response.output_text
        self.messages.append(
            {"role": "assistant", "content": [{"type": "output_text", "text": reply}]}
        )

        # first_input = next((m["content"][0]["text"] for m in self.messages if m["role"]=="user"),"")
        # self.save_conversation(response.id,first_input)
        return reply

    def new_session(self):
        self.messages = [
            {"role":"system",
            "content":[{"type":"input_text","text":"You are a helpful assistant."}]}
        ]

    def query(self, input):

        command = input.strip().split()

        if not command:
            return "Empty call"

        if "/download" in command:

            doctype = 'txt'
            length = 'last'

            if len(command) >= 2:
                doctype = command[1].lower()
            if len(command) >= 3:
                length = command[2].lower()

            self.download_reply(doctype, length)
            return f"Downloaded conversation as {doctype.upper()}"


        if "/list" in command:
            return self.list_conversations()

        if "/load" in command:
            if not command[1]:
                return "Specify which conversation to load"
            return self.load_conversations(command[1])

        if "/new" in command:
            custom_prompt = " ".join(command[1:])
            self.current_file = None
            self.resp_id = ""
            self.conv_id = ""
            if custom_prompt:
                self.messages = [
                    {"role": "system",
                    "content":[{"type":"input_text","text":custom_prompt}]}
                ]
                return f"New session initiated with: \"{custom_prompt.title()}\""
            else:
                self.new_session()
                return "New session initiated"

        if "/model" in command:
            if command[-1] == "?":
                return f"Current model set to: {self.model}"
            self.model = command[1]
            return f"Model set to {self.model}"


        if "/temp" in command:
            try:
                self.temperature = float(command[1])
                return f"Temperature set to {self.temperature}"
            except ValueError:
                return "Invalid temperature"

        if "/file" in command:
            fpaths, cparts = [], []
            for i in command[1:]:
                if os.path.exists(i):
                    fpaths.append(i)
                else:
                    cparts.append(i)
            prompt = " ".join(cparts)
            self.add_file(fpaths, prompt)
                    

        elif "/image" in command:
            ipaths, cparts = [], []
            for i in command[1:]:
                if os.path.exists(i):
                    ipaths.append(i)
                else:
                    cparts.append(i)
            prompt = " ".join(cparts)
            self.add_image(ipaths, prompt)


        elif "/dir" in command:
            dirpaths, cparts = [],[]
            for i in command[1:]:
                if os.path.isdir(i):
                    dirpaths.append(i)
                else:
                    cparts.append(i)

            prompt = " ".join(cparts)
            self.add_dir(dirpaths,prompt)

        else:
            # Normal text message
            self.add_message(
                {"role": "user", "content": [{"type": "input_text", "text": input}]}
            )

        return self.get_resp()


if __name__ == "__main__":
    _ = load_dotenv(find_dotenv())
    api_key = os.environ.get("OPENAI_API_KEY")
    chat_instance = ChatGPTAPIClient(api_key)

    print("Hello good Sir")
    print("List and load previous conversations using /list, /load <ident>")
    print("Set your model using /model")
    print("Set your temperature using /temp")
    print("/file for file input and /image for image input, followed by a prompt if you like")
    print("/dir to pass in folders")
    print("\"\"\" to start a multiline entry")
    print("Start new sessions with /new")
    print("exit or quit to end")

    buffer = []
    multiline = False

    while True:
        try:
            line = input(">> ")
            if line.lower() in ["exit", "quit"]:
                if chat_instance.resp_count > 0:
                    response_id = chat_instance.resp_id
                    conv_id = chat_instance.conv_id
                    first_input = next((m["content"][0]["text"] for m in chat_instance.messages if m["role"]=="user"),"")
                    chat_instance.save_conversation(response_id,conv_id,first_input)
                print("Goodbye!")
                break

            if line.strip().startswith('"""'):
                if not multiline:
                    multiline = True
                    buffer = []
                    print("(multiline mode — type triple quotes again to send)")
                else:
                    multiline = False
                    combined_input = "\n".join(buffer)
                    reply = chat_instance.query(combined_input)
                    print(f"GPT: {reply}\n")
                continue


            if multiline:
                buffer.append(line)
                continue


            reply = chat_instance.query(line)
            print(f"GPT: {reply}\n")

        except Exception as e:
            print(f"Error: {e}\n")


