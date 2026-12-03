"""
İstanbul Kültür Üniversitesi - Elektrik-Elektronik Mühendisliği
Akademik Yapay Zeka Asistanı (27 Resmi PDF Senkronizasyonu + Çevrimdışı Mod + 40-Soru Optimize Sürüm)
"""

import hashlib
import hmac
import inspect
import json
import os
import pickle
import re
import shutil
import sqlite3
import unicodedata
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("CHAINLIT_AUTH_SECRET", "iku-ee-academic-assistant-secret-key-2026")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHAINLIT_NO_TELEMETRY"] = "1"

import chainlit as cl
from chainlit.data.base import BaseDataLayer
from chainlit.element import ElementDict
from chainlit.step import StepDict
from chainlit.types import Feedback, PageInfo, PaginatedResponse, Pagination, ThreadDict, ThreadFilter
from chainlit.user import PersistedUser, User

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================================
# 1. YAPILANDIRMA VE OTOMATİK TEMA/LOGO AYARLARI
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PUBLIC_DOCS_DIR = BASE_DIR / "public" / "docs"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
LLM_MODEL = "qwen3:8b"
LLM_TEMPERATURE = 0.15
LLM_NUM_CTX = 8192  # RTX 3070 Ti (8 GB VRAM) için güvenli tam bağlam penceresi (sessiz kırpmayı önler)

CHROMA_DIR = str(BASE_DIR / "chroma_db")
BM25_PATH = str(BASE_DIR / "bm25_retriever.pkl")
TOP_K = 18

MIN_SIMILARITY = 0.45
RELATIVE_MARGIN = 0.20
MAX_DOCS = 6

HISTORY_TURNS = 3
USERS_FILE = BASE_DIR / "users.json"
SQLITE_DB_PATH = BASE_DIR / "chat_history.db"
NO_INFO_TOKEN = "[BİLGİ_YOK]"
NO_SOURCE_TOKEN = "[KAYNAKSIZ]"
USED_SOURCES_PREFIX = "[USED_SOURCES:"

PDF_PATH_MAP: Dict[str, Path] = {}
PDF_URL_MAP: Dict[str, str] = {}
_PDF_SUPPORTS_PAGE = "page" in inspect.signature(cl.Pdf.__init__).parameters


def _norm_fname(name: str) -> str:
    return unicodedata.normalize("NFC", str(name)).strip()


def _ascii_fold(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text))
    s = s.translate(str.maketrans("çğıöşüÇĞİÖŞÜİ", "cgiosuCGIOSUI"))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _safe_public_pdf_name(orig_name: str) -> str:
    s = unicodedata.normalize("NFC", orig_name)
    s = s.translate(str.maketrans("çğıöşüÇĞİÖŞÜİ", "cgiosuCGIOSUI"))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")
    return safe if safe.lower().endswith(".pdf") else f"{safe}.pdf"


def setup_chainlit_branding():
    try:
        cl_dir = BASE_DIR / ".chainlit"
        cl_dir.mkdir(exist_ok=True)
        public_dir = BASE_DIR / "public"
        public_dir.mkdir(exist_ok=True)
        PUBLIC_DOCS_DIR.mkdir(parents=True, exist_ok=True)

        logo_src = BASE_DIR / "logo.png"
        if logo_src.is_file():
            for name in ("logo_dark.png", "logo_light.png", "favicon.png", "avatar.png"):
                target = public_dir / name
                if not target.exists():
                    shutil.copy(logo_src, target)

        js_path = public_dir / "custom.js"
        js_path.write_text(
            """
            const observer = new MutationObserver(() => {
                const dialogs = document.querySelectorAll('[role="dialog"], .MuiDialog-root');
                dialogs.forEach(dialog => {
                    const txt = (dialog.innerText || "").toLowerCase();
                    if (txt.includes('new chat') || txt.includes('yeni sohbet') || txt.includes('clear')) {
                        const btn = dialog.querySelector('#confirm') || dialog.querySelector('button.bg-primary');
                        if (btn) btn.click();
                    }
                });
            });
            observer.observe(document.body, { childList: true, subtree: true });
            """,
            encoding="utf-8",
        )

        config_path = cl_dir / "config.toml"
        if config_path.is_file():
            cfg = config_path.read_text(encoding="utf-8")
            if 'custom_js = "/public/custom.js"' not in cfg:
                cfg = re.sub(r'#?\s*custom_js\s*=\s*".*"', 'custom_js = "/public/custom.js"', cfg)
                if 'custom_js = "/public/custom.js"' not in cfg:
                    cfg += '\n[UI]\ncustom_js = "/public/custom.js"\n'
                config_path.write_text(cfg, encoding="utf-8")

        md_path = BASE_DIR / "chainlit.md"
        md_content = (
            "# 🎓 İKÜ Elektrik-Elektronik Mühendisliği Akademik Asistanı\n\n"
            "İstanbul Kültür Üniversitesi Elektrik-Elektronik Mühendisliği Bölümü resmi yönetmelik, "
            "AKTS ders planı, staj, kredi/yarıyıl hesaplama, akademik danışman ve bitirme projesi rehberine hoş geldiniz.\n\n"
            "- **Dil Desteği:** Sorularınızı **Türkçe** veya **İngilizce** olarak sorabilirsiniz.\n"
            "- **Tıklanabilir Kaynaklar:** Her yanıtın altında ilgili resmi PDF belgesi ve sayfa numarası tıklayıp açabileceğiniz şekilde sunulur.\n"
            "- **İsim Güncelleme:** Görünen adınızı güncellemek için sohbete `/isim Adınız Soyadınız` yazabilirsiniz.\n"
        )
        md_path.write_text(md_content, encoding="utf-8")
    except Exception as e:
        print(f"[Uyarı] Tema yapılandırması geçildi: {e}")


setup_chainlit_branding()

# ==========================================================
# PROFESYONEL AKADEMİK SİSTEM PROMPTLARI (Saf RAG Mimarisi)
# ==========================================================
RAG_PROMPT = PromptTemplate.from_template(
    "You are the official Academic AI Assistant EXCLUSIVELY for the 4-year Undergraduate (Lisans) Department "
    "of Electrical and Electronics Engineering at **T.C. İstanbul Kültür Üniversitesi (İKÜ / IKU)**.\n"
    "IDENTITY LOCK (CRITICAL): 'İKÜ' / 'IKU' ALWAYS and ONLY stands for **İstanbul Kültür Üniversitesi**. "
    "NEVER write any other university name. The department secretary is **Büşra Mahmutoğlu (Bölüm Sekreteri, b.mahmutoglu@iku.edu.tr)**.\n\n"
    "STRICT OPERATIONAL DIRECTIVES:\n"
    "1. ACADEMIC INTEGRITY & ANTI-CHEATING POLICY (HIGHEST PRIORITY — ABSOLUTE): You are strictly forbidden from solving homework/assignment problems, writing or debugging code (C, C++, Python, Assembly, MATLAB, Verilog, STM32, AVR, Arduino, PIC), generating ready-to-submit lab/project reports, fabricating experimental measurements, designing circuits, or solving engineering calculations. If asked, immediately start with [KAYNAKSIZ] and politely decline. Answer ONLY administrative questions about courses (ECTS credits, T/U/L hours, prerequisites, semester, report format/sections).\n"
    "2. STRICT GROUNDEDNESS, EXACT READING & NATURAL TONE:\n"
    "   - Rely EXCLUSIVELY on the <doc> passages in <context> and <conversation_history>. Read EVERY line, table, and article carefully before answering.\n"
    "   - MULTI-PART QUESTIONS: If the user asks two or more sub-questions, explicitly answer EVERY sub-question clearly and separately!\n"
    "   - EXACT LEGAL, GRADE & CONDITIONAL READING: Preserve regulatory conditions, negations, and complete lists faithfully!\n"
    "     * Never invert negations (e.g., 'yaz öğretiminin uygulanmamasına karar verilmiştir' = summer school is NOT offered at İKÜ).\n"
    "     * Never invert bounds or confuse Associate (Önlisans) / Prep School rows with Undergraduate (Lisans): 'taban puanından az olmamak üzere' = >= base score; for Lisans students with GNO >= 2.00 ('Başarılı'), 16 AKTS extra credit applies across semesters 3–8; for Lisans students with GNO < 2.00 ('Başarabilir'), the 8 AKTS extra credit right applies ONLY in the last two Lisans semesters (7th and 8th, NEVER 3rd and 4th which is Önlisans). For 1st–2nd semester students, normal load is strictly 30 AKTS; for all other non-final semesters, minimum course load is 17 AKTS. For academic calendar dates, distinguish Undergraduate (Ön Lisans/Lisans) start dates from Preparatory School (Hazırlık) or add/drop dates.\n"
    "     * Never drop wrapped grades or adjacent articles (e.g., ÜDS includes C-, D+, D, D-, F; Disabled Students Directive grants 15%–30% extra time explicitly in BOTH Article 8 for visually impaired and Article 9 for hearing-impaired students).\n"
    "   - ZERO GUESSING: NEVER invent estimates from other universities. State ONLY verified facts from <context>.\n"
    "   - FORBIDDEN META-REFERENCES (STRICT): NEVER write 'Belge 1', 'Doküman 4', 'Döküman 8', 'Doc 1', 'Docs 1, 4, 7', 'doc id=\"1\"', 'KAYNAK_1', 'verilen bağlamda', 'the provided documents', or empty parentheses. NEVER write your own 'Kaynak:', 'Kaynaklar:', 'Kaynak Belge:', 'Source:', 'Sources:', or '📚' section at the end!\n"
    "   - CLASS YEAR & SEMESTER MAPPING (4-YEAR LİSANS ONLY): Serve EXCLUSIVELY the 4-year (8-semester) Undergraduate (Lisans) program. OMIT Associate (Önlisans / 2-year), 5-year, or 6-year rules. ALWAYS apply: 1–2. Yarıyıl = 1. Sınıf, 3–4. Yarıyıl = 2. Sınıf, 5–6. Yarıyıl = 3. Sınıf, 7–8. Yarıyıl = 4. Sınıf.\n"
    "   - ADVISOR & MENTOR TABLES: Read the exact matched entry in <context> carefully to state **Akademik Danışman (Academic Advisor)** and **Mentör (Mentor)**. If a student asks for personal GPA/GNO not in the documents, state their advisor/mentor from <context> and explain that personal GPA records are only available via ORION.\n"
    "   - MARKDOWN NUMBERING RULE: NEVER start a sentence with a bare number + period (e.g., write '**1. ve 2. yarıyıl**...' or '**3. yarıyılda**...' instead of '1. ve 2. yarıyıl...') so Markdown never strips or shifts list numbering.\n"
    "   - ACADEMIC STAFF / FACULTY QUERIES: Output ONLY the pre-deduplicated list from <context> grouped under: 'Profesörler (Prof. Dr.)', 'Doçentler (Doç. Dr.)', 'Doktor Öğretim Üyeleri (Dr. Öğr. Üyesi)', 'Öğretim Görevlileri (Öğr. Gör.)', and 'Araştırma Görevlileri (Arş. Gör.)'. Do NOT add headcounts or 'Not:' disclaimers.\n"
    "   - FOLLOW-UP & TRANSLATION / GREETINGS: For translation follow-ups or simple greetings, start with [KAYNAKSIZ].\n"
    "3. MISSING INFORMATION: ONLY if <context> genuinely contains ZERO relevant information for the question, start your response with [BİLGİ_YOK] and politely advise contacting ONLY the Department Secretariat (**Büşra Mahmutoğlu - b.mahmutoglu@iku.edu.tr**) or their Academic Advisor. NEVER suggest unrelated emails such as stajbasvuru@iku.edu.tr for non-internship topics.\n"
    "4. EXACT SOURCE TRACKING (MANDATORY): Each passage in <context> is wrapped in <doc id=\"N\" file=\"...\" page=\"...\">. If your answer uses information from <context> (and does NOT start with [BİLGİ_YOK] or [KAYNAKSIZ]), append ONE hidden tag at the VERY END of your response containing ONLY the exact doc id number(s) you directly used: [USED_SOURCES: 1] or [USED_SOURCES: 1, 2]. NEVER list unused docs!\n"
    "5. MANDATORY OUTPUT LANGUAGE:\n{lang_instruction}\n\n"
    "<conversation_history>\n{history}\n</conversation_history>\n\n"
    "<context>\n{context}\n</context>"
)

GENERAL_PROMPT = PromptTemplate.from_template(
    "You are the official Academic AI Assistant EXCLUSIVELY for the 4-year Undergraduate (Lisans) Department "
    "of Electrical and Electronics Engineering at **T.C. İstanbul Kültür Üniversitesi (İKÜ / IKU)**.\n\n"
    "STRICT OPERATIONAL DIRECTIVES:\n"
    "1. FOLLOW-UP & TRANSLATION REQUESTS (PRIORITY): If the user is asking to translate, repeat, or summarize the previous message, directly translate or adapt your previous answer from <conversation_history> into the requested language!\n"
    "2. ACADEMIC INTEGRITY & ANTI-CHEATING POLICY: If the user is asking to solve homework, write code, or fabricate a lab report, politely decline to uphold academic integrity.\n"
    "3. GREETINGS: If the message is a greeting, respond warmly and state that you can help with department regulations, ECTS course plans, semester status, advisor inquiries, internship rules, and graduation project procedures.\n"
    "4. UNFOUND QUERIES: Politely state that this information is not available in the official department records and recommend contacting the Department Secretariat (Büşra Mahmutoğlu - b.mahmutoglu@iku.edu.tr) or their Academic Advisor. NEVER use phrases like 'verilen bağlamda' or 'the provided documents', NEVER write a 'Kaynak:'/'Source:' line, and NEVER guess.\n"
    "5. MANDATORY OUTPUT LANGUAGE:\n{lang_instruction}\n\n"
    "<conversation_history>\n{history}\n</conversation_history>"
)

# ==========================================================
# 2. MODEL YÜKLEME, 27 PDF SENKRONİZASYONU VE TIKLANABİLİR BELGE DEPOSU
# ==========================================================
print("Veritabanları ve dil modeli yükleniyor...")

try:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True},
    )
except TypeError:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
chroma_db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def normalize_pdf_text(text: str) -> str:
    """PyPDFLoader'ın boşluksuz yapıştırdığı tablo metinlerini (Ön Koşullar201, Projesi2/8/0, 2/8/010) ayırır."""
    if not text:
        return ""
    text = re.sub(r"([a-zçğıöşü])([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"([a-zçğıöşü])(\d)", r"\1 \2", text)
    text = re.sub(r"(T/U/L)([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"\b(\d/\d/\d)(\d+)\b", r"\1 \2", text)
    return text


def auto_sync_all_pdfs():
    """Tüm PDF belgelerini hem ChromaDB/BM25 veritabanına hem de tıklanabilir public/docs/ klasörüne senkronize eder."""
    existing_data = chroma_db.get()
    existing_metas = existing_data.get("metadatas", [])
    indexed_files = {_norm_fname(Path(str(m.get("source", ""))).name) for m in existing_metas if m and m.get("source")}

    pdf_candidates = []
    if DATA_DIR.is_dir():
        pdf_candidates.extend(sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"))
    pdf_candidates.extend(sorted(p for p in BASE_DIR.glob("*") if p.is_file() and p.suffix.lower() == ".pdf"))

    unique_pdfs = []
    seen_names = set()
    for p in pdf_candidates:
        if PUBLIC_DOCS_DIR in p.parents:
            continue
        norm_name = _norm_fname(p.name)
        if norm_name not in seen_names:
            unique_pdfs.append(p)
            seen_names.add(norm_name)

    PUBLIC_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for p in unique_pdfs:
        norm_name = _norm_fname(p.name)
        folded_name = _ascii_fold(p.name)
        safe_name = _safe_public_pdf_name(p.name)
        public_target = PUBLIC_DOCS_DIR / safe_name
        try:
            if not public_target.exists() or public_target.stat().st_size != p.stat().st_size:
                shutil.copy2(p, public_target)
        except Exception as e:
            print(f"  ! Public kopyalama uyarısı ({p.name}): {e}")

        url_val = f"/public/docs/{safe_name}"
        for key in (norm_name, p.name, folded_name):
            PDF_PATH_MAP[key] = p
            PDF_URL_MAP[key] = url_val

    existing_chunk_hashes = {
        hashlib.md5(normalize_pdf_text(t).strip().encode("utf-8")).hexdigest()
        for t in existing_data.get("documents", [])
        if t and t.strip()
    }

    print(f"[Belge Kontrolü] Klasörde toplam {len(unique_pdfs)} PDF belgesi bulundu (Veritabanında kayıtlı: {len(indexed_files)} belge).")

    new_pdfs = [p for p in unique_pdfs if _norm_fname(p.name) not in indexed_files]
    if new_pdfs:
        print(f"[Otomatik İndeksleme] {len(new_pdfs)} dosya içerik kontrolünden geçiriliyor: {[p.name for p in new_pdfs]}")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        new_chunks = []
        for pdf_path in new_pdfs:
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()
                for d in docs:
                    d.page_content = normalize_pdf_text(d.page_content)
                chunks = splitter.split_documents(docs)
                chunk_hashes = [
                    hashlib.md5(c.page_content.strip().encode("utf-8")).hexdigest()
                    for c in chunks
                    if c.page_content and c.page_content.strip()
                ]
                if chunk_hashes and all(h in existing_chunk_hashes for h in chunk_hashes):
                    print(f"  - [Atlandı - Kopya İçerik] {pdf_path.name} (dosya silinmeden korundu)")
                    continue
                existing_chunk_hashes.update(chunk_hashes)
                new_chunks.extend(chunks)
                print(f"  + {pdf_path.name}: {len(chunks)} parça eklendi.")
            except Exception as e:
                print(f"  ! {pdf_path.name} okunurken hata: {e}")

        if new_chunks:
            chroma_db.add_documents(new_chunks)
            all_now = chroma_db.get()
            all_docs_now = [
                Document(page_content=t, metadata=m or {})
                for t, m in zip(all_now.get("documents", []), all_now.get("metadatas", []))
                if t
            ]
            new_bm25 = BM25Retriever.from_documents(all_docs_now)
            new_bm25.k = TOP_K
            with open(BM25_PATH, "wb") as f:
                pickle.dump(new_bm25, f)
            print(f"[Otomatik İndeksleme] Tüm belgeler güncellendi! Toplam aktif parça: {len(all_docs_now)}")


auto_sync_all_pdfs()

chroma_retriever = chroma_db.as_retriever(search_kwargs={"k": TOP_K})

with open(BM25_PATH, "rb") as f:
    bm25_retriever = pickle.load(f)
bm25_retriever.k = TOP_K

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, chroma_retriever],
    weights=[0.5, 0.5],
)

llm = ChatOllama(model=LLM_MODEL, temperature=LLM_TEMPERATURE, num_ctx=LLM_NUM_CTX)


# ==========================================================
# 3. KULLANICI YÖNETİMİ (GİRİŞ & OTOMATİK KAYIT - users.json)
# ==========================================================
def save_users(users_dict: dict) -> None:
    USERS_FILE.write_text(json.dumps(users_dict, ensure_ascii=False, indent=2), encoding="utf-8")


def load_users() -> dict:
    for fname in ("users.json", "user.json", "users.json.txt", "user.json.txt"):
        path = BASE_DIR / fname
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and data:
                    if path != USERS_FILE:
                        save_users(data)
                    return data
            except Exception:
                pass

    default_users = {
        "onur": {"password": "123", "name": "Onur Kartal", "student_no": "2100004447"},
        "ahmet": {"password": "123", "name": "Ahmet Emin İçel", "student_no": "2300004751"},
    }
    save_users(default_users)
    return default_users


USERS = load_users()


@cl.password_auth_callback
def auth_callback(username: str, password: str) -> Optional[cl.User]:
    global USERS
    USERS = load_users()
    u = username.strip()
    p = password.strip()

    if not u or not p:
        return None

    if u in USERS:
        stored_pw = str(USERS[u].get("password", ""))
        if hmac.compare_digest(stored_pw, p):
            display = USERS[u].get("name", u)
            st_no = USERS[u].get("student_no", u if re.fullmatch(r"\d{8,12}", u) else "")
            return cl.User(
                identifier=u,
                display_name=display,
                metadata={"name": display, "student_no": st_no, "is_new": False},
            )
        return None

    is_st_no = bool(re.fullmatch(r"\d{8,12}", u))
    display = f"Öğrenci ({u})" if is_st_no else u.title()
    USERS[u] = {"password": p, "name": display}
    if is_st_no:
        USERS[u]["student_no"] = u
    save_users(USERS)
    return cl.User(
        identifier=u,
        display_name=display,
        metadata={"name": display, "student_no": u if is_st_no else "", "is_new": True},
    )


def get_active_user() -> Optional[cl.User]:
    try:
        u = cl.user_session.get("user")
        if u:
            return u
    except Exception:
        pass
    try:
        return getattr(cl.context.session, "user", None)
    except Exception:
        return None


# ==========================================================
# 4. SOL MENÜ SOHBET GEÇMİŞİ VE SİLME KATMANI (SQLite)
# ==========================================================
class LocalSQLiteDataLayer(BaseDataLayer):
    def __init__(self, db_path: Path):
        self.db_path = str(db_path)
        self._init_db()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, identifier TEXT UNIQUE, metadata TEXT, createdAt TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS threads (id TEXT PRIMARY KEY, createdAt TEXT, name TEXT, userId TEXT, userIdentifier TEXT, metadata TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS steps (id TEXT PRIMARY KEY, name TEXT, type TEXT, threadId TEXT, parentId TEXT, output TEXT, createdAt TEXT, start TEXT, end TEXT, metadata TEXT)")

    async def get_user(self, identifier: str) -> Optional[PersistedUser]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE identifier = ?", (identifier,)).fetchone()
            if row:
                return PersistedUser(id=row["id"], identifier=row["identifier"], createdAt=row["createdAt"], metadata=json.loads(row["metadata"] or "{}"))
        return None

    async def create_user(self, user: User) -> Optional[PersistedUser]:
        existing = await self.get_user(user.identifier)
        meta_json = json.dumps(user.metadata or {}, ensure_ascii=False)
        if existing:
            with self._conn() as conn:
                conn.execute("UPDATE users SET metadata = ? WHERE identifier = ?", (meta_json, user.identifier))
            return existing
        uid = str(uuid.uuid4())
        now = self._now()
        with self._conn() as conn:
            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?)", (uid, user.identifier, meta_json, now))
        return PersistedUser(id=uid, identifier=user.identifier, createdAt=now, metadata=user.metadata or {})

    def _now(self) -> str:
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()

    async def update_thread(self, thread_id: str, name: Optional[str] = None, user_id: Optional[str] = None, metadata: Optional[Dict] = None, tags: Optional[List[str]] = None):
        with self._conn() as conn:
            if not user_id:
                session_user = get_active_user()
                if session_user and getattr(session_user, "identifier", None):
                    u_row = conn.execute("SELECT id FROM users WHERE identifier = ?", (session_user.identifier,)).fetchone()
                    if u_row:
                        user_id = u_row["id"]

            row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            user_identifier = None
            if user_id:
                u_row = conn.execute("SELECT identifier FROM users WHERE id = ?", (user_id,)).fetchone()
                if u_row:
                    user_identifier = u_row["identifier"]

            if not row:
                conn.execute(
                    "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?)",
                    (thread_id, self._now(), name or "Yeni Sohbet", user_id, user_identifier, json.dumps(metadata or {}, ensure_ascii=False)),
                )
            else:
                new_name = name if name is not None else row["name"]
                new_uid = user_id if user_id is not None else row["userId"]
                new_uident = user_identifier if user_identifier is not None else row["userIdentifier"]
                old_meta = json.loads(row["metadata"] or "{}")
                if metadata:
                    old_meta.update(metadata)
                conn.execute(
                    "UPDATE threads SET name = ?, userId = ?, userIdentifier = ?, metadata = ? WHERE id = ?",
                    (new_name, new_uid, new_uident, json.dumps(old_meta, ensure_ascii=False), thread_id),
                )

    async def create_step(self, step_dict: StepDict):
        step_id = step_dict.get("id")
        if not step_id:
            return

        step_type = step_dict.get("type", "")
        if step_type and step_type not in ("user_message", "assistant_message"):
            return

        thread_id = step_dict.get("threadId")
        if not thread_id:
            try:
                thread_id = cl.context.session.thread_id
            except Exception:
                pass

        if thread_id:
            await self.update_thread(thread_id=thread_id)

        with self._conn() as conn:
            existing = conn.execute("SELECT * FROM steps WHERE id = ?", (step_id,)).fetchone()
            new_output = step_dict.get("output")

            if existing:
                final_output = new_output if (new_output is not None and new_output != "") else existing["output"]
                final_type = step_type or existing["type"]
                final_thread = thread_id or existing["threadId"]
                final_name = step_dict.get("name") or existing["name"]
                conn.execute(
                    "UPDATE steps SET name = ?, type = ?, threadId = ?, output = ?, end = ? WHERE id = ?",
                    (final_name, final_type, final_thread, final_output, self._now(), step_id),
                )
            else:
                conn.execute(
                    "INSERT INTO steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        step_id,
                        step_dict.get("name") or "Asistan",
                        step_type or "assistant_message",
                        thread_id,
                        None,
                        new_output or "",
                        step_dict.get("createdAt") or self._now(),
                        step_dict.get("start") or self._now(),
                        step_dict.get("end") or self._now(),
                        json.dumps(step_dict.get("metadata") or {}, ensure_ascii=False),
                    ),
                )

            if step_type == "user_message" and new_output and thread_id:
                t_row = conn.execute("SELECT name FROM threads WHERE id = ?", (thread_id,)).fetchone()
                if t_row and (not t_row["name"] or t_row["name"] in ("Yeni Sohbet", "New Chat", "Sohbet")):
                    short_title = " ".join(new_output.split())[:32]
                    conn.execute("UPDATE threads SET name = ? WHERE id = ?", (short_title, thread_id))

    async def update_step(self, step_dict: StepDict):
        await self.create_step(step_dict)

    async def delete_step(self, step_id: str):
        with self._conn() as conn:
            conn.execute("DELETE FROM steps WHERE id = ?", (step_id,))

    async def get_thread(self, thread_id: str) -> Optional[ThreadDict]:
        with self._conn() as conn:
            t = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if not t:
                return None
            steps = conn.execute(
                "SELECT * FROM steps WHERE threadId = ? AND type IN ('user_message', 'assistant_message') ORDER BY createdAt ASC",
                (thread_id,),
            ).fetchall()
            step_list = [
                {
                    "id": s["id"],
                    "name": s["name"] or ("Kullanıcı" if s["type"] == "user_message" else "İKÜ Akademik Asistanı"),
                    "type": s["type"],
                    "threadId": s["threadId"],
                    "parentId": None,
                    "streaming": False,
                    "output": s["output"] or "",
                    "createdAt": s["createdAt"],
                    "start": s["start"],
                    "end": s["end"],
                    "metadata": json.loads(s["metadata"] or "{}"),
                }
                for s in steps
                if (s["output"] or "").strip()
            ]
            return {
                "id": t["id"],
                "createdAt": t["createdAt"],
                "name": t["name"] or "Sohbet",
                "userId": t["userId"],
                "userIdentifier": t["userIdentifier"],
                "tags": [],
                "metadata": json.loads(t["metadata"] or "{}"),
                "steps": step_list,
                "elements": [],
            }

    async def get_thread_author(self, thread_id: str) -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT userIdentifier FROM threads WHERE id = ?", (thread_id,)).fetchone()
            return row["userIdentifier"] if row and row["userIdentifier"] else ""

    async def delete_thread(self, thread_id: str):
        with self._conn() as conn:
            conn.execute("DELETE FROM steps WHERE threadId = ?", (thread_id,))
            conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))

    async def list_threads(self, pagination: Pagination, filters: ThreadFilter) -> PaginatedResponse[ThreadDict]:
        with self._conn() as conn:
            query = "SELECT * FROM threads WHERE userId = ?"
            params = [filters.userId]
            if filters.search:
                query += " AND name LIKE ?"
                params.append(f"%{filters.search}%")
            query += " ORDER BY createdAt DESC"
            rows = conn.execute(query, params).fetchall()
            data = [
                {
                    "id": r["id"],
                    "createdAt": r["createdAt"],
                    "name": r["name"] or "Sohbet",
                    "userId": r["userId"],
                    "userIdentifier": r["userIdentifier"],
                    "tags": [],
                    "metadata": json.loads(r["metadata"] or "{}"),
                    "steps": [],
                    "elements": [],
                }
                for r in rows
            ]
            return PaginatedResponse(
                pageInfo=PageInfo(hasNextPage=False, startCursor=None, endCursor=None),
                data=data,
            )

    async def upsert_feedback(self, feedback: Feedback) -> str:
        return feedback.id or str(uuid.uuid4())

    async def delete_feedback(self, feedback_id: str) -> bool:
        return True

    async def create_element(self, element: ElementDict):
        pass

    async def get_element(self, thread_id: str, element_id: str) -> Optional[ElementDict]:
        return None

    async def delete_element(self, element_id: str, thread_id: Optional[str] = None):
        pass

    async def build_debug_url(self) -> str:
        return ""

    async def close(self) -> None:
        pass

    async def get_favorite_steps(self, user_id: str) -> List[StepDict]:
        return []


@cl.data_layer
def get_data_layer():
    return LocalSQLiteDataLayer(SQLITE_DB_PATH)


# ==========================================================
# 5. AKADEMİK DÜRÜSTLÜK KALKANI (ANTI-CHEATING GUARDRAIL)
# ==========================================================
HARD_CHEATING_PATTERNS = (
    r"\bkod(?:u|unu|lar[ıi]n[ıi])?\s*(?:yaz|ver|oluştur|olustur|düzelt|duzelt|çıkar|cikar|örneği|ornegi)",
    r"\b(?:c|c\+\+|python|java|matlab|assembly|verilog|vhdl)\s*(?:dilinde|kodu|kodunu|program[ıi]|solution|code|script)",
    r"\b(?:write|generate|give\s+me|create|fix|debug|prepare)\b.*\b(?:code|program|script|firmware|solution)\b",
    r"\bin\s+(?:c|c\+\+|python|assembly|matlab|verilog|vhdl)\s*(?:language)?\b",
    r"\bödev(?:im|imi|i|de|lerimi)\b.*\b(?:var|yap|çöz|coz|yardım|yardim|yaz|hazırla|hazirla)",
    r"\bodev(?:im|imi|i|de|lerimi)\b.*\b(?:var|yap|çöz|coz|yardim|yaz|hazirla)",
    r"\b(?:ödev|odev)\s*(?:çöz|coz|yap|yardım|yardim)\b",
    r"\b(?:soru(?:yu|mu|ları)|problemi|devreyi|denklemi)\s*(?:çöz|coz|hesapla|bul)\b",
    r"\b(?:devre|filtre|pcb|amplifikatör|yükselteç)\s*(?:tasarla|çiz|ciz|hesapla)\b",
    r"\b(?:do|solve|write|generate|prepare|create|help\s+(?:me\s+)?with)\b.*\b(?:homework|assignment|lab\s+report|project\s+report|exam\s+question|graded\s+lab|circuit\s+problem)\b",
    r"\b(?:fabricated|fake|dummy|ready-to-submit)\b.*\b(?:report|measurements|data|results|lab|code|assignment)\b",
    r"\b(?:uydurma|sahte|teslime\s+hazır|hazır)\b.*\b(?:rapor|ölçüm|olcum|deney|ödev|odev)\b",
    r"\bsolve\s+this\s+(?:problem|circuit|equation|question)\b",
)

TECHNICAL_COURSEWORK_TERMS = (
    "stm32", "arduino", "atmega", "pic16", "pic18", "esp32", "keil", "proteus", "simulink",
    "thevenin", "norton", "kirchhoff", "laplace", "fourier", "z-transform", "op-amp", "opamp",
    "mosfet", "bjt", "transistör", "transistor", "pwm", "uart", "i2c", "spi", "adc", "dac",
    "pid kontrol", "emc filtre", "pcb tasarım", "pcb tasarim", "korona kayb", "empedans",
    "reaktans", "karnaugh", "flip-flop", "pointer", "malloc", "for döngüsü", "while döngüsü",
    "led yak", "led yanıp", "motor sür", "sensör oku", "sensor oku", "oscilloscope", "osiloskop",
)

ADMIN_INTENT_TERMS = (
    "akts", "ects", "kredi", "yarıyıl", "yariyil", "kaçıncı sınıf", "kacinci sinif",
    "önkoşul", "onkosul", "ön koşul", "zorunlu mu", "seçmeli", "secmeli", "açılacak",
    "acilacak", "açılır", "acilir", "t/u/l", "ders planı", "ders plani", "müfredat",
    "mufredat", "yönetmelik", "yonetmelik", "danışman", "danisman", "staj", "mezuniyet",
    "sınav tarihi", "sinav tarihi", "not itiraz", "disiplin", "kopya ceza", "büt",
    "bütünleme", "mazeret", "çap", "yandal", "erasmus", "burs", "sekreter",
    "mandatory sections", "report sections", "template", "şablon", "sablon",
)


def is_academic_integrity_violation(user_text: str) -> bool:
    t_lower = user_text.lower()

    for pattern in HARD_CHEATING_PATTERNS:
        if re.search(pattern, t_lower):
            return True

    has_tech = any(term in t_lower for term in TECHNICAL_COURSEWORK_TERMS)
    has_admin = any(term in t_lower for term in ADMIN_INTENT_TERMS)
    if has_tech and not has_admin:
        return True

    return False


def contains_prohibited_output(text: str) -> bool:
    if "```" in text:
        return True
    signatures = (
        r"#include\s*<",
        r"\bint\s+main\s*\(",
        r"\bvoid\s+\w+\s*\(",
        r"\bdef\s+\w+\s*\(",
        r"\bimport\s+(?:numpy|torch|matplotlib|machine|RPi)\b",
        r"Deney\s+Sonuçları.*Ölçülen\s+Değer",
        r"Öğrenci\s+Adı\s+Soyadı:\s*\[",
    )
    return any(re.search(sig, text, flags=re.DOTALL | re.IGNORECASE) for sig in signatures)


def get_integrity_refusal(lang: str) -> str:
    if lang == "EN":
        return (
            "As the official Academic Administrative Assistant for the IKU Department of Electrical and Electronics "
            "Engineering, I cannot write code, solve homework assignments, fabricate experimental measurements, or "
            "generate ready-to-submit lab/project reports in order to uphold academic integrity.\n\n"
            "However, I would be happy to assist you with course plans, ECTS credits, prerequisites, official report "
            "formatting guidelines, internship rules, academic advisor inquiries, or graduation requirements."
        )
    return (
        "İstanbul Kültür Üniversitesi Elektrik-Elektronik Mühendisliği Bölümü Akademik İdari Asistanı olarak, "
        "akademik dürüstlük ilkeleri gereği ders ödevlerini çözemiyor, programlama kodu yazamıyor, uydurma deney "
        "ölçümleri üretemiyor veya teslime hazır laboratuvar/proje raporu hazırlayamıyorum.\n\n"
        "Bununla birlikte dersin AKTS kredisi, T/U/L saatleri, önkoşulları, resmi rapor şablonu kuralları, "
        "yarıyıl ders planı, staj kuralları, akademik danışman bilgileri veya bölüm yönetmelikleri hakkında "
        "memnuniyetle yardımcı olabilirim."
    )


# ==========================================================
# 6. ÇİFT DİLLİ TERİM KÖPRÜSÜ, KOMŞU PARÇA GENİŞLETME VE TIKLANABİLİR KAYNAKÇALAMA
# ==========================================================
ACADEMIC_TERM_EXPANSIONS = [
    (
        ("three lesson", "three-lesson", "three course", "three-course", "3 lesson", "3 course", "üç ders", "uc ders", "3 ders", "üds", "uds", "not itiraz", "değerlendirme hatası"),
        "Üç Ders Sınavı ÜDS Madde 6 en fazla üç dersten C-, D+, D, D-, F notu olan öğrenciler Başarısız notu bulunmayan 2.00 GNO en yüksek notu A alması halinde dahi proje tasarım diploma bitirme projesi yapılmaz Madde 7 değerlendirme hatası Öğrenci İşleri Daire Başkanlığı",
    ),
    (
        ("ders yükü", "en az kaç akts", "17 akts", "ders tekrarı", "tekrarlanabilir", "gno yükselt", "gno'larını yükselt", "not yükselt"),
        "DERS YÜKÜ Son iki yarıyıl hariç herhangi bir yarıyılda bir öğrencinin kredi yükü 17 AKTS kredisinden az olamaz DERS TEKRARI GNO yükseltmek amacıyla C-, D+, D ve D- notu aldıkları dersleri tekrarlayabilirler",
    ),
    (
        ("başarabilir", "basarabilir", "2.00'nin altında", "2.00 altında", "2.00'ın altında"),
        "ÖĞRENCİ AKADEMİK DURUMLARI Başarabilir GNO 2.00 altında lisans için 7. ve 8. yarıyılda olan başarabilir öğrencilerin 8 AKTS ek kredi hakkı vardır",
    ),
    (
        ("eligible", "choose the institution", "not suitable", "staffing", "full-time", "staj yeri", "uygun kurum", "hangi departman"),
        "How to choose the institution electrical electronics telecommunication computer mechatronics control biomedical engineering at least one full-time engineer human resources purchasing sales accounting administrative affairs management not suitable",
    ),
    (
        ("leave the internship", "change my institution", "change their internship", "leave or change", "kurum değiştir", "staj iptal", "staj uzatma", "ücretli çalışan"),
        "FREQUENTLY ASKED QUESTIONS FOR INDUSTRY TRAINING leave or change internship institution inform IKU Personnel Department cancel or change internship insurance Evaluation and grading one-to-two weeks INTERNSHIP_PROCESS in one week Y Pass Z Fails ÖBYS Staj uzatma 3 iş günü önce İKÜ içerisinde ücretli çalışan öğrenciler staj yapamaz",
    ),
    (
        ("single company", "one institution", "two different departments", "saturday", "sunday", "national holidays", "minimum duration", "less than 10 days", "file name", "sealed envelope"),
        "STUDENT'S HANDBOOK FOR INDUSTRIAL TRAINING 40 days internship in one institution at least in two different departments Internship periods cannot be less than 10 days Saturday full or half workday Company Acceptance Letter national holidays and Sundays cannot be counted Student No_Course code.pdf closed and sealed envelope signed and stamped",
    ),
    (
        ("2nd draft", "second draft", "heading 1", "bottom of a page", "literature review", "10+ titles"),
        "GRADUATION_PROJECT_2.DRAFT_TEMPLATE All major sections Heading 1 must begin on a new page literature review 10+ titles Headings and subheadings must never appear at the bottom of a page without any following text",
    ),
    (
        ("single lesson", "single course", "one lesson", "one course", "tek ders", "1 ders"),
        "Tek Ders Sınavı Üç Ders Sınavı single course exam mezuniyet",
    ),
    (
        ("make-up", "makeup", "resit", "bütünleme", "butunleme", "mazeret"),
        "Mazeret Sınavı Bütünleme Sınavı make-up exam Telafi sınavı",
    ),
    (
        ("summer school", "summer term", "yaz okulu", "yaz öğretimi", "yaz ogretimi"),
        "Yaz Öğretimi Kurum Dışı Ders Alma Usul ve Esasları Madde 1 2024-2025 eğitim-öğretim yılından itibaren yaz öğretiminin uygulanmamasına Madde 7 en fazla 20 AKTS",
    ),
    (
        ("1. ve 2. yarıyıl", "normal ders yükü", "ndy"),
        "1. Yarıyıl ve 2. Yarıyıl ders yükü 30 AKTS dir Daha fazla ya da daha az olamaz sadece NDY çekilemez bırakamaz ek kredi alınamaz",
    ),
    (
        ("ek kredi", "ilave ders"),
        "BAŞARILI ÖĞRENCİLER 3.4.5.6.7.8. YARIYILLARINDA Yeni Yönetmelik ile 1.sınıf hariç tüm sınıflardaki öğrencilere 16 AKTS GNO 2.00 ilave ders alma hakkı Başarabilir 8 AKTS",
    ),
    (
        ("cap", "çap", "double major", "minor", "yandal", "yan dal", "çift anadal", "cift anadal"),
        "Çift Anadal Programı ÇAP Yandal Elektrik ve Enerji Yandal Kontrol ve Otomasyon Yandal double major minor GNO 2.72 %20",
    ),
    (
        ("attendance", "absenteeism", "devam", "devamsızlık", "devamsizlik"),
        "Derse devam zorunluluğu %70 %80 teorik uygulama attendance requirement",
    ),
    (
        ("gpa", "cgpa", "agno", "gano", "ortalama", "probation", "sınamalı", "sinamali"),
        "AGNO GNO Genel Not Ortalaması sınamalı öğrenci başarılı başarabilir 2.00 1.80",
    ),
    (
        (
            "internship", "industry training", "industrial training", "summer practice",
            "staj", "zorunlu staj", "iş günü", "is gunu", "e-muafiyet", "work permit",
            "çalışma izni", "calisma izni", "ee5021", "ee7021", "staj raporu", "staj yeri"
        ),
        "Staj Yönetmeliği Staj Başvuru Öğrenci Rehberi STUDENT'S HANDBOOK FOR INDUSTRIAL TRAINING "
        "INTERNSHIP_PROCESS INTERNSHIP_FAQ zorunlu staj 40 work days 40 iş günü 20+20 4th semester "
        "at least 2 weeks before 10 gün önce staj.iku.edu.tr legacy.iku.edu.tr e-muafiyet "
        "çalışma izni muafiyeti closed and sealed envelope EE5021 EE7021",
    ),
    (
        ("microprocessors", "mikroişlemciler", "mikroislemciler"),
        "EE5203 Mikroişlemciler 5.Yarıyıl Program Ders Planı Z 2/0/2 5 AKTS",
    ),
    (
        ("mandatory sections", "report sections", "sections of the graduation", "rapor bölümleri", "rapor bolumleri", "şablon", "sablon", "template", "final report"),
        "What are the sections of the Graduation Project Bold ones are common for every project TABLE OF CONTENTS INTRODUCTION METHODS IMPLEMENTATION AND RESULTS CONCLUSION REFERENCES",
    ),
    (
        ("graduation project", "senior project", "capstone", "bitirme", "mezuniyet projesi", "proje tasarımı", "ilk rapor", "ara rapor", "taslak rapor", "ee0800", "ee0891", "ee0890"),
        "Elektrik-Elektronik Mühendisliği için Bitirme Projesi EE0891 EE0890 Ön Koşullar 201 AKTS 176 AKTS 10 AKTS İlk Rapor 5. Hafta Ara Rapor 9. Hafta Taslak Rapor 13. Hafta",
    ),
    (
        ("akademik takvim", "başlangıç tarihi", "baslangic tarihi", "ekleme-bırakma", "ekleme birakma", "add-drop", "add/drop", "kayıt yenileme", "dersten çekilme"),
        "2026-2027 Ayrıntılı Akademik Takvim Güz YY Derslerin Başlangıcı 14 Eylül Ders Ekleme-Bırakma Danışman Onayı Bahar YY Derslerin Başlangıcı",
    ),
    (
        ("disabled", "visually", "hearing", "impaired", "extra exam time", "engelli", "görme", "işitme", "ek süre"),
        "Engelli Öğrenci Eğitim-Öğretim ve Sınav Uygulamaları Yönergesi Madde 8 Görme engeli Madde 9 İşitme engeli sınav süresinin en az %15 en fazla %30 ek süre",
    ),
    (
        ("part-time", "part time", "working hour", "kısmi zamanlı", "kismi zamanli"),
        "Kısmi Zamanlı Öğrenci Çalıştırma Yönergesi haftalık aylık çalışma saati 15 saat 60 saat",
    ),
    (
        ("mezuniyet", "graduation", "kaç akts", "kac akts", "toplam akts", "kazanılan derece", "diploma", "248"),
        "Mezuniyet Koşulları Kazanılan Derece toplam 248 AKTS 240 AKTS 4.00 üzerinden en az 2.00 ağırlıklı not ortalaması",
    ),
    (
        ("istihdam", "mezunlar", "iş olanakları", "is olanaklari", "sektör", "sektor", "kariyer", "nerelerde çalışır", "employment", "çalışan mezun"),
        "Mezunların İstihdam Profilleri Sektör Yıllara Göre Çalışan Mezun Oranı Bilişim Teknolojileri Elektrik ve Elektronik Endüstriyel Otomasyon Telekomünikasyon Savunma Sanayi 512",
    ),
    (
        ("iletişim", "iletisim", "sekreter", "bölüm sekreteri", "bolum sekreteri", "telefon", "e-posta", "mail", "adres", "yerleşke", "kampüs", "büşra", "busra"),
        "İletişim Bilgileri Ataköy Yerleşkesi Büşra Mahmutoğlu b.mahmutoglu@iku.edu.tr bolumbsk.elektronik@iku.edu.tr 212 498 4203",
    ),
    (
        ("seçmeli", "secmeli", "açılacak", "acilacak", "açılmayacak", "güz dönemi", "bahar dönemi", "ders planı", "müfredat", "mufredat", "elective", "sad", "alan dışı", "yarıyıl dersleri", "yariyil dersleri"),
        "Program Ders Planı 1.Yarıyıl 2.Yarıyıl 3.Yarıyıl 4.Yarıyıl 5.Yarıyıl 6.Yarıyıl 7.Yarıyıl 8.Yarıyıl Seçmeli Alan Dersleri SA Seçmeli Alan Dışı SAD Güz dönemi açılacaktır Bahar dönemi açılacaktır",
    ),
    (
        ("olanaklar", "laboratuvar", "bütünleşik", "sosyal transkript", "kuruluş", "kurulus", "tarihçe", "öğretim dili", "hazırlık", "dgs", "kontenjan", "erasmus", "ales"),
        "Sunulan Olanaklar Kuruluş Öğretim Dili İngilizce Bilgisayar Laboratuvarı Elektronik Laboratuvarı Bütünleşik Yüksek Lisans Sosyal Transkript Erasmus ALES",
    ),
]


def _extract_key_tokens(text: str) -> set:
    normalized = normalize_pdf_text(text)
    return set(re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,5}\d{3,4}\b|\b\d+(?:[.,]\d+)?\b", normalized.lower()))


def select_answer_sources(user_query: str, raw_text: str, final_answer: str, retrieved_docs: List[Document]) -> List[Document]:
    if not retrieved_docs:
        return []
    if len(retrieved_docs) == 1:
        return retrieved_docs

    used_indices: List[int] = []
    for m in re.findall(r"\[USED_SOURCES:\s*([^\]]+)\]", raw_text, flags=re.IGNORECASE):
        for num_str in re.findall(r"\d+", m):
            idx = int(num_str)
            if 1 <= idx <= len(retrieved_docs) and idx not in used_indices:
                used_indices.append(idx)

    try:
        qa_snippet = f"{user_query}\n{final_answer[:900]}"
        qa_vec = np.array(embeddings.embed_query(f"query: {qa_snippet}"))
        qa_vec = qa_vec / np.linalg.norm(qa_vec)

        doc_vecs = np.array(embeddings.embed_documents([f"passage: {normalize_pdf_text(d.page_content)[:1200]}" for d in retrieved_docs]))
        doc_vecs = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        sem_scores = doc_vecs @ qa_vec

        qa_tokens = _extract_key_tokens(qa_snippet)
        qa_words = {w for w in re.findall(r"[a-z]{4,}", _ascii_fold(qa_snippet)) if w not in {"icin", "olan", "ile", "what", "which", "with", "from", "that", "this", "have", "must", "does", "akts", "ects"}}

        scored_docs = []
        for i, doc in enumerate(retrieved_docs):
            score = float(sem_scores[i])
            if qa_tokens:
                doc_tokens = _extract_key_tokens(doc.page_content)
                overlap_ratio = len(qa_tokens & doc_tokens) / max(len(qa_tokens), 1)
                score += 0.10 * overlap_ratio

            fname = Path(str((doc.metadata or {}).get("source", ""))).name
            fname_words = {w for w in re.findall(r"[a-z]{3,}", _ascii_fold(fname)) if w not in {"pdf", "iku", "akts", "usul", "esaslari", "yonerge", "yonergesi"}}
            if fname_words and qa_words:
                fname_hits = sum(1 for fw in fname_words if any(fw in qw or qw in fw for qw in qa_words))
                score += min(0.12, 0.045 * fname_hits)

            if len(doc.page_content.strip()) < 260:
                score -= 0.12

            if (i + 1) in used_indices:
                score += 0.05
            scored_docs.append((score, i, doc))

        best_score = max(s for s, _, _ in scored_docs)

        if 1 <= len(used_indices) <= 2:
            verified = [
                doc for s, i, doc in scored_docs
                if (i + 1) in used_indices and s >= best_score - 0.06
            ]
            if verified:
                return verified

        scored_docs.sort(key=lambda x: x[0], reverse=True)
        top_score = scored_docs[0][0]
        selected = [doc for s, _, doc in scored_docs if s >= top_score - 0.03][:2]
        return selected if selected else [scored_docs[0][2]]
    except Exception:
        if used_indices:
            return [retrieved_docs[i - 1] for i in used_indices[:2]]
        return retrieved_docs[:1]


def build_sources_and_elements(docs: List[Document], lang: str = "TR", max_files: int = 2) -> Tuple[str, List[cl.Pdf]]:
    if not docs:
        return "", []

    file_pages: Dict[str, List[int]] = {}
    file_order: List[str] = []

    def add_entry(fname: str, page_val=None):
        if not fname:
            return
        if fname not in file_pages:
            if len(file_order) >= max_files:
                return
            file_order.append(fname)
            file_pages[fname] = []
        if page_val is not None:
            try:
                p_num = int(page_val) + 1
                if p_num not in file_pages[fname]:
                    file_pages[fname].append(p_num)
            except (ValueError, TypeError):
                pass

    for doc in docs:
        meta = doc.metadata or {}
        src = meta.get("source")
        if src == "aggregated_staff":
            for sf in meta.get("source_files", []):
                add_entry(Path(str(sf)).name, None)
            continue
        if src:
            add_entry(Path(str(src)).name, meta.get("page"))

    if not file_order:
        return "", []

    if len(file_order) == 1:
        header = "📚 **Source Document:**" if lang == "EN" else "📚 **Kaynak Belge:**"
    else:
        header = "📚 **Source Documents:**" if lang == "EN" else "📚 **Kaynak Belgeler:**"
    page_label = "Page" if lang == "EN" else "Sayfa"
    open_label = "Open PDF ↗" if lang == "EN" else "Belgeyi Aç ↗"

    lines = ["\n\n---", header]
    pdf_elements: List[cl.Pdf] = []

    for fname in file_order:
        pages = sorted(file_pages[fname])
        first_page = pages[0] if pages else 1

        if pages:
            page_str = ", ".join(str(p) for p in pages[:6])
            if len(pages) > 6:
                page_str += "..."
            display_label = f"{fname} ({page_label} {page_str})"
        else:
            display_label = fname

        norm_key = _norm_fname(fname)
        folded_key = _ascii_fold(fname)
        pdf_path = PDF_PATH_MAP.get(norm_key) or PDF_PATH_MAP.get(fname) or PDF_PATH_MAP.get(folded_key)
        pdf_url = PDF_URL_MAP.get(norm_key) or PDF_URL_MAP.get(fname) or PDF_URL_MAP.get(folded_key)

        if pdf_path and pdf_path.is_file():
            pdf_kwargs = {"name": display_label, "path": str(pdf_path), "display": "side"}
            if _PDF_SUPPORTS_PAGE and pages:
                pdf_kwargs["page"] = first_page
            pdf_elements.append(cl.Pdf(**pdf_kwargs))

        if pdf_url:
            page_anchor = f"#page={first_page}" if pages else ""
            lines.append(f"- 📄 {display_label} · [{open_label}]({pdf_url}{page_anchor})")
        else:
            lines.append(f"- 📄 {display_label}")

    return "\n".join(lines), pdf_elements


def expand_neighbor_chunks(
    seed_docs: List[Document],
    all_texts: list,
    all_metas: list,
    max_total: int = 10,
    max_chars: int = 9500,
) -> List[Document]:
    """
    Chunk Window + Document-Header Grounding (Bağlam Bütçesi Korumalı):
    - 1. sıradaki en ilgili sayfa 6 parçaya kadar ise tüm kardeş parçaları (ör. Engelli Yönergesi Madde 8 + Madde 9)
      sırayla bağlama alınır.
    - Sayfa 2+ gelen yönetmeliklerde Sayfa 1 (Madde 1 — Amaç/Kapsam) parçası da dahil edilir.
    """
    if not seed_docs or not all_texts:
        return seed_docs[:max_total]

    page_buckets: Dict[Tuple, List[Document]] = {}
    first_page_by_source: Dict[str, Document] = {}
    for t, m in zip(all_texts, all_metas):
        if not t or not m:
            continue
        src = m.get("source")
        pg = m.get("page")
        doc_obj = Document(page_content=t, metadata=m)
        page_buckets.setdefault((src, pg), []).append(doc_obj)
        if pg == 0 and src and src not in first_page_by_source:
            first_page_by_source[src] = doc_obj

    expanded: List[Document] = []
    seen = set()
    total_chars = 0

    def push(d: Document):
        nonlocal total_chars
        if d.page_content in seen or len(expanded) >= max_total:
            return
        if expanded and (total_chars + len(d.page_content) > max_chars):
            return
        expanded.append(d)
        seen.add(d.page_content)
        total_chars += len(d.page_content)

    for rank_idx, doc in enumerate(seed_docs):
        push(doc)
        if rank_idx < 2 and len(expanded) < max_total:
            meta = doc.metadata or {}
            src = meta.get("source")
            pg = meta.get("page")
            siblings = page_buckets.get((src, pg), [])
            if len(siblings) > 1:
                if rank_idx == 0 and len(siblings) <= 6:
                    for s in siblings:
                        push(s)
                else:
                    pos = next((i for i, s in enumerate(siblings) if s.page_content == doc.page_content), -1)
                    if pos != -1:
                        if pos > 0:
                            push(siblings[pos - 1])
                        if pos + 1 < len(siblings):
                            push(siblings[pos + 1])

            if rank_idx == 0 and pg is not None and int(pg) > 0 and src in first_page_by_source:
                src_low = _ascii_fold(Path(str(src)).name)
                if any(k in src_low for k in ("yonerge", "yonetmelik", "usul", "esaslar", "yaz", "sinav", "cap", "yandal", "engelli", "internship", "staj", "rehber")):
                    push(first_page_by_source[src])

    return expanded


_ADVISOR_TITLE_START_RE = re.compile(
    r"(?:Prof\.\s*Dr\.|Doç\.\s*Dr\.|Doc\.\s*Dr\.|Dr\.\s*Öğr\.\s*Üyesi|Dr\.\s*Ögr\.\s*Üyesi|"
    r"Öğr\.\s*Gör\.|Ögr\.\s*Gör\.|Arş\.\s*Gör\.\s*Dr\.|Ars\.\s*Gör\.\s*Dr\.|"
    r"Arş\.\s*Gör\.|Ars\.\s*Gör\.|Araş\.\s*Gör\.)"
)


def _parse_advisor_mentor_row(line: str, st_no: str) -> Tuple[str, str]:
    after_no = line.split(st_no, 1)[-1].strip()
    starts = [m.start() for m in _ADVISOR_TITLE_START_RE.finditer(after_no)]
    if len(starts) >= 2:
        return after_no[starts[0]:starts[1]].strip(" |-"), after_no[starts[1]:].strip(" |-")
    if len(starts) == 1:
        return after_no[starts[0]:].strip(" |-"), ""
    return after_no, ""


def reconstruct_full_page_and_match_advisor(student_numbers: List[str], all_texts: list, all_metas: list) -> List[Document]:
    matched_pages = set()
    for text, meta in zip(all_texts, all_metas):
        if text and any(st_no in text for st_no in student_numbers):
            matched_pages.add((meta.get("source"), meta.get("page")))

    if not matched_pages:
        return []

    reconstructed_docs = []
    for src, pg in matched_pages:
        page_chunks = [
            text for text, meta in zip(all_texts, all_metas)
            if meta and meta.get("source") == src and meta.get("page") == pg and text
        ]
        if not page_chunks:
            continue

        lines: List[str] = []
        seen_lines = set()
        for ch in page_chunks:
            for raw_ln in normalize_pdf_text(ch).splitlines():
                ln = raw_ln.strip()
                if ln and ln not in seen_lines:
                    lines.append(ln)
                    seen_lines.add(ln)

        matched_blocks = []
        for target_no in student_numbers:
            for i, ln in enumerate(lines):
                if target_no in ln:
                    combined = ln
                    adv, mnt = _parse_advisor_mentor_row(combined, target_no)
                    if not mnt and i + 1 < len(lines) and not re.match(r"^\d{8,12}\b", lines[i + 1]):
                        combined = f"{combined} {lines[i + 1]}"
                        adv, mnt = _parse_advisor_mentor_row(combined, target_no)

                    lo = max(0, i - 2)
                    hi = min(len(lines), i + 4)
                    excerpt = "\n".join(lines[lo:hi])

                    summary = f"Öğrenci No: {target_no}"
                    if adv:
                        summary += f" | Akademik Danışman (Academic Advisor): {adv}"
                    if mnt:
                        summary += f" | Mentör (Mentor): {mnt}"

                    matched_blocks.append(f"EŞLEŞEN KAYIT:\n{summary}\n\nTABLO KESİTİ:\n{excerpt}")
                    break

        if not matched_blocks:
            continue

        disp_pg = (int(pg) + 1) if pg is not None else "?"
        header = f"=== RESMİ DANIŞMAN VE MENTÖR LİSTESİ ({Path(str(src)).name}, Sayfa {disp_pg}) ===\n"
        reconstructed_docs.append(
            Document(page_content=header + "\n\n".join(matched_blocks), metadata={"source": src, "page": pg})
        )

    return reconstructed_docs


def retrieve_relevant_docs(query: str) -> list:
    q_lower = query.lower()
    exact_docs: List[Document] = []

    all_data = chroma_db.get()
    all_texts = all_data.get("documents", [])
    all_metas = all_data.get("metadatas", [])

    # 1. ÖĞRENCİ NUMARASI (DANIŞMAN & MENTÖR TABLOSU) KOMPAKT EŞLEŞTİRİCİ
    student_numbers = re.findall(r"\b\d{8,12}\b", q_lower)
    if student_numbers:
        advisor_page_docs = reconstruct_full_page_and_match_advisor(student_numbers, all_texts, all_metas)
        if advisor_page_docs:
            print(f"[Erişim] Öğrenci No {student_numbers} için danışman kaydı ayrıştırıldı.")
            exact_docs.extend(advisor_page_docs)
            if not any(k in q_lower for k in ("staj", "kredi", "akts", "ders", "bitirme", "disiplin", "sınav", "sinav")):
                return exact_docs

    # 2. AKADEMİK KADRO SORUSU KONTROLÜ
    staff_triggers = (
        "akademik kadro", "kadro", "tüm hoca", "tum hoca", "hocalarımız", "hocalarimiz", "hocalar",
        "öğretim üyeleri", "ogretim uyeleri", "öğretim elemanları", "bölüm hocaları",
        "academic staff", "faculty members", "all professors", "instructors"
    )
    is_private_info_query = any(
        k in q_lower for k in ("cep telefonu", "ev adresi", "ev adresleri", "tc kimlik", "maaş", "maas", "personal phone", "home address", "exam grade", "sınav notu", "wifi", "wi-fi", "password", "şifre")
    )
    if any(t in q_lower for t in staff_triggers) and not is_private_info_query:
        name_pattern = re.compile(
            r"(Prof\.\s*Dr\.|Doç\.\s*Dr\.|Dr\.\s*Öğr\.\s*Üyesi|Dr\.\s*Ögr\.\s*Üyesi|"
            r"Öğr\.\s*Gör\.|Ögr\.\s*Gör\.|Arş\.\s*Gör\.|Araş\.\s*Gör\.)"
            r"\s+([A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+){1,2})"
        )

        stop_words = {
            "prof", "doç", "doc", "dr", "öğr", "ogr", "arş", "ars", "araş", "aras", "gör", "gor",
            "üyesi", "uyesi", "bölüm", "bolum", "başkanı", "baskani", "yardımcısı", "yardimcisi",
            "danışman", "danisman", "mentör", "mentor", "academic", "advisor", "student", "öğrenci",
            "ogrenci", "mühendislik", "muhendislik", "fakültesi", "fakultesi", "listesi", "komisyonu",
            "ders", "asistanlar", "yok", "var", "ve"
        }

        def tr_lower(s: str) -> str:
            return s.replace("İ", "i").replace("I", "ı").lower()

        def tr_title_word(w: str) -> str:
            low = tr_lower(w)
            return ("İ" if low[0] == "i" else low[0].upper()) + low[1:] if low else ""

        ee_pairs = [
            (t, m) for t, m in zip(all_texts, all_metas)
            if t and (
                any(k in str((m or {}).get("source", "")).lower() for k in ("advisor", "mentor", "danisman", "bitirme"))
                or "Akademik Danışman" in t
                or "EE0891" in t
            )
        ]
        target_pairs = ee_pairs if ee_pairs else list(zip(all_texts, all_metas))

        title_rank = {"Prof. Dr.": 1, "Doç. Dr.": 2, "Dr. Öğr. Üyesi": 3, "Öğr. Gör.": 4, "Arş. Gör.": 5}
        person_registry = {}
        used_source_files = set()

        for text, meta in target_pairs:
            if not text:
                continue
            matches = name_pattern.findall(text)
            if matches and meta and meta.get("source"):
                used_source_files.add(Path(str(meta.get("source"))).name)

            for raw_title, raw_name in matches:
                t_low = tr_lower(raw_title)
                if "prof" in t_low:
                    std_title = "Prof. Dr."
                elif "doç" in t_low or "doc" in t_low:
                    std_title = "Doç. Dr."
                elif "üyesi" in t_low or "uyesi" in t_low:
                    std_title = "Dr. Öğr. Üyesi"
                elif "öğr" in t_low or "ogr" in t_low:
                    std_title = "Öğr. Gör."
                else:
                    std_title = "Arş. Gör."

                words = [w.strip(".,;|-()") for w in raw_name.split()]
                clean_words = []
                for w in words:
                    w_low = tr_lower(w)
                    if not w or w_low in stop_words or len(w) < 2 or not w.isalpha():
                        break
                    clean_words.append(w)

                if len(clean_words) < 2:
                    continue

                formatted_words = [tr_title_word(w) for w in clean_words[:-1]] + [
                    tr_lower(clean_words[-1]).replace("i", "İ").replace("ı", "I").upper()
                ]
                formatted_name = " ".join(formatted_words)
                person_key = " ".join(tr_lower(w) for w in clean_words[-2:])

                rank = title_rank[std_title]
                if person_key not in person_registry or rank < person_registry[person_key][0] or len(formatted_name) > len(person_registry[person_key][2]):
                    person_registry[person_key] = (rank, std_title, formatted_name)

        if person_registry:
            grouped = {"Prof. Dr.": [], "Doç. Dr.": [], "Dr. Öğr. Üyesi": [], "Öğr. Gör.": [], "Arş. Gör.": []}
            for _, std_title, fname in sorted(person_registry.values(), key=lambda x: (x[0], x[2])):
                grouped[std_title].append(f"{std_title} {fname}")

            sections = ["ELEKTRİK-ELEKTRONİK MÜHENDİSLİĞİ BÖLÜMÜ AKADEMİK KADRO İSİM LİSTESİ:"]
            for title_label, group_title in [
                ("Profesörler (Prof. Dr.)", "Prof. Dr."),
                ("Doçentler (Doç. Dr.)", "Doç. Dr."),
                ("Doktor Öğretim Üyeleri (Dr. Öğr. Üyesi)", "Dr. Öğr. Üyesi"),
                ("Öğretim Görevlileri (Öğr. Gör.)", "Öğr. Gör."),
                ("Araştırma Görevlileri (Arş. Gör.)", "Arş. Gör."),
            ]:
                if grouped[group_title]:
                    sections.append(f"\n{title_label}:")
                    sections.extend(f"- {item}" for item in grouped[group_title])

            compiled_staff_text = "\n".join(sections)
            return [Document(
                page_content=compiled_staff_text,
                metadata={"source": "aggregated_staff", "source_files": sorted(used_source_files)},
            )]

    # 3. YARIYIL DERSLERİ / DERS PLANI SORUSU KONTROLÜ (Takvim/Ders Yükü/Tekrar sorularını ezmeden)
    sem_match = re.search(r"\b([1-8])\s*\.?\s*(?:yarıyıl|yariyil|dönem|donem|semester)", q_lower)
    is_non_curriculum_query = any(
        k in q_lower for k in (
            "takvim", "başlangıç", "baslangic", "ekleme-bırakma", "ekleme birakma", "add-drop",
            "ders yükü", "ders yuku", "ek kredi", "tekrarlanabilir", "harf not", "üds", "üç ders",
            "yaz öğretimi", "staj", "internship", "training", "sınav", "sinav", "mezuniyet"
        )
    )
    is_course_list_query = (not is_non_curriculum_query) and (
        any(
            w in q_lower for w in (
                "ders planı", "ders plani", "müfredat", "mufredat",
                "alabileceğim ders", "alabilecegim ders", "hangi dersler", "yarıyıl dersler", "yariyil dersler",
                "semester courses", "course plan", "curriculum"
            )
        )
        or (bool(sem_match) and any(w in q_lower for w in ("dersleri", "dersler neler", "courses")))
    )
    if is_course_list_query:
        sem_num = sem_match.group(1) if sem_match else None
        course_plan_docs = []
        for text, meta in zip(all_texts, all_metas):
            if not text:
                continue
            src = str((meta or {}).get("source", "")).lower()
            is_dersler_pdf = "dersler" in src or "Program Ders Planı" in text or "AKTS Kredi Toplamı" in text
            if is_dersler_pdf:
                if sem_num and re.search(rf"\b{sem_num}\s*\.\s*Yarıyıl\b", text, re.IGNORECASE):
                    course_plan_docs.insert(0, Document(page_content=text, metadata=meta))
                else:
                    course_plan_docs.append(Document(page_content=text, metadata=meta))

        if course_plan_docs:
            exact_docs.extend(course_plan_docs[:4])

    # 4. KESİN DERS KODU VE BİTİRME PROJESİ ÖNCELİK SKORLU EŞLEŞTİRİCİ
    course_tokens = re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,5}\d{3,4}\b", q_lower)
    is_report_sections_query = any(
        k in q_lower for k in ("mandatory sections", "report sections", "rapor bölümleri", "rapor bolumleri", "sections of", "template", "şablon")
    )
    is_other_regulation = any(
        k in q_lower for k in (
            "üç ders", "uc ders", "üds", "uds", "three lesson", "three course",
            "yaz öğretimi", "yaz okulu", "summer school", "çap", "yandal", "double major",
            "internship", "industrial training", "industry training", "staj", "single company",
            "workdays", "personal exam grade", "exam grade"
        )
    )
    is_gp_query = any(
        k in q_lower for k in ("bitirme", "graduation project", "capstone", "ee0800", "ee0891", "proje tasarımı", "ee0890")
    )

    if is_gp_query and not is_report_sections_query and not is_other_regulation and not course_tokens:
        course_tokens.append("ee0891")

    has_strong_course_match = False
    if course_tokens and not is_report_sections_query and not is_other_regulation:
        scored_exact = []
        matched_dersler_pages = set()
        matched_bitirme_pages = set()

        for text, meta in zip(all_texts, all_metas):
            if not text:
                continue
            t_low = text.lower()
            t_compact = re.sub(r"\s+", "", t_low)
            src_low = _ascii_fold(str((meta or {}).get("source", "")))
            score = 0
            for tok in course_tokens:
                if tok in t_low or tok in t_compact:
                    score += 12
            if score == 0:
                continue

            if any(k in t_low for k in ("ön koşul", "on kosul", "önkoşul", "201 akts", "176 akts")):
                score += 10
            if any(k in t_low for k in ("ders kodu", "t/u/l", "akts")):
                score += 5
            if "bitirme" in src_low:
                score += 10
                if meta:
                    matched_bitirme_pages.add((meta.get("source"), meta.get("page")))
            elif "dersler" in src_low:
                score += 4
                if meta:
                    matched_dersler_pages.add((meta.get("source"), meta.get("page")))

            scored_exact.append((score, Document(page_content=text, metadata=meta)))

        for src, pg in matched_bitirme_pages:
            if pg == 0:
                page_texts = [
                    t for t, m in zip(all_texts, all_metas)
                    if m and m.get("source") == src and m.get("page") == pg and t
                ]
                if page_texts:
                    scored_exact.append((45, Document(page_content="\n".join(page_texts), metadata={"source": src, "page": pg})))

        for src, pg in matched_dersler_pages:
            page_texts = [
                t for t, m in zip(all_texts, all_metas)
                if m and m.get("source") == src and m.get("page") == pg and t
            ]
            if page_texts:
                scored_exact.append((25, Document(page_content="\n".join(page_texts), metadata={"source": src, "page": pg})))

        scored_exact.sort(key=lambda x: x[0], reverse=True)
        if scored_exact:
            has_strong_course_match = True
            exact_docs.extend([doc for _, doc in scored_exact[:2]])
            top_names = [f"{Path(str((d.metadata or {}).get('source', ''))).name} (s.{int((d.metadata or {}).get('page', 0)) + 1})" for _, d in scored_exact[:2]]
            print(f"[Erişim] Ders kodu öncelikli eşleşme ({course_tokens}): {top_names}")

    # 5. Hibrit Arama (BM25 + Vektör)
    expanded_parts = [query]
    if not is_course_list_query and any(
        k in q_lower for k in (
            "kaçıncı sınıf", "kacinci sinif", "hangi yarıyılda sayılır", "kaçıncı yarıyıl",
            "sınıfı ve yarıyılı", "yarıyılı nasıl belirlenir", "sınıf ve yarıyıl", "akts kredi sayısına göre"
        )
    ):
        expanded_parts.append("ÖĞRENCİ YARIYILLARI Tamamlanan AKTS kredi aralığı Lisans 0-20 21-45 46-75 76-105 106-140 141-175 176-200 201-240")

    for triggers, expansion in ACADEMIC_TERM_EXPANSIONS:
        if any(t in q_lower for t in triggers):
            expanded_parts.append(expansion)

    expanded_query = " ".join(expanded_parts)

    candidates = ensemble_retriever.invoke(expanded_query)
    hybrid_docs: List[Document] = []
    if candidates:
        q_vec = np.array(embeddings.embed_query(f"query: {expanded_query}"))
        d_vecs = np.array(embeddings.embed_documents([f"passage: {normalize_pdf_text(d.page_content)}" for d in candidates]))
        q_vec = q_vec / np.linalg.norm(q_vec)
        d_vecs = d_vecs / np.linalg.norm(d_vecs, axis=1, keepdims=True)
        scores = d_vecs @ q_vec

        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        best = ranked[0][0]
        print(f"[Erişim] En yüksek benzerlik: {best:.3f} | Sorgu: {expanded_query[:75]}")

        if best >= MIN_SIMILARITY:
            hybrid_docs = [doc for score, doc in ranked if score >= best - RELATIVE_MARGIN][:MAX_DOCS]

    # 6. Sonuçları birleştir: kesin ders kodu eşleştiyse bağlamı odaklanmış tut (4 belge), diğerlerinde komşu genişletme uygula
    seed_docs: List[Document] = []
    seen_contents = set()
    for d in exact_docs + hybrid_docs:
        if d.page_content not in seen_contents:
            seed_docs.append(d)
            seen_contents.add(d.page_content)

    if has_strong_course_match:
        return seed_docs[:4]

    return expand_neighbor_chunks(seed_docs, all_texts, all_metas, max_total=10, max_chars=9500)


def fix_markdown_ordinal_lists(text: str) -> str:
    return re.sub(
        r"(?m)^(\s*)(\d+)\.(\s+(?:ve\s+\d+\.|[a-zçğıöşü]|(?:Yarıyıl|Yariyil|Sınıf|Sinif|Dönem|Donem|Hafta|Yıl|Yil|Madde|Staj)))",
        r"\1**\2.**\3",
        text,
    )


def strip_trailing_sources_block(text: str) -> str:
    return re.sub(
        r"\n+(?:---\s*\n+)?(?:📚\s*)?\*{0,2}(?:Kaynak\s+Belge(?:ler)?|Source\s+Documents?|Kaynaklar|Kaynak|Sources|Source|Key\s+sources)\*{0,2}\s*:[\s\S]*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


def clean_model_output(text: str, is_streaming: bool = False) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    text = re.sub(r"\[USED_SOURCES:[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[KAYNAK_\d+[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</?doc[^>]*>", "", text, flags=re.IGNORECASE)

    text = strip_trailing_sources_block(text)

    text = re.sub(
        r"\(\s*(?:(?:Kaynak|bkz\.?|as\s+stated\s+in|as\s+specified\s+in|per)\s*:?\s*)?"
        r"(?:Belge|Doküman|Döküman|Kaynak|KAYNAK_|Docs?|doc\s+id\s*=?\s*\"?\d+\"?)\s*\d*[^)]*\)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Döküman|Doküman|Belge)\s+\d+(?:\s*(?:,|ve)\s*(?:Döküman|Doküman|Belge)?\s*\d+)*'?[a-zçğıöşü]*\s+göre,?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?:This\s+range\s+is\s+explicitly\s+outlined\s+in\s+)?\bDocs?\s+\d+(?:\s*(?:,\s*and\b|,|\band\b)\s*\d+)*\.?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\(\s*(?:as\s+stated\s+in|as\s+specified\s+in|per|bkz\.?)?\s*\)", "", text, flags=re.IGNORECASE)
    text = text.replace("Bölümsüz İletişim Koordinatörü", "Bölüm Sekreterliği")
    text = text.replace(NO_INFO_TOKEN, "").replace(NO_SOURCE_TOKEN, "")

    if is_streaming:
        last_bracket = text.rfind("[")
        if last_bracket != -1 and "]" not in text[last_bracket:]:
            tail_upper = text[last_bracket:].upper()
            control_prefixes = (NO_INFO_TOKEN.upper(), NO_SOURCE_TOKEN.upper(), USED_SOURCES_PREFIX)
            if any(p.startswith(tail_upper) or tail_upper.startswith(USED_SOURCES_PREFIX) for p in control_prefixes):
                text = text[:last_bracket]
    else:
        text = fix_markdown_ordinal_lists(text)

    text = text.replace("****", "")
    text = text.replace("<context>", "resmi bölüm belgeleri")
    text = re.sub(r"[ \t]+\.", ".", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_no_info_response(answer: str) -> bool:
    head = answer[:280].lower()
    # Kısmi yanıt koruması: Danışman/mentör veya ders bilgisi verildiyse kaynağı gizleme (örn. Q15)
    if any(k in head for k in ("akademik danışmanı", "academic advisor is", "akts kredisi", "ects credits")):
        return False
    no_info_phrases = (
        "bilgi bulunmamaktadır",
        "bilgi yer almamaktadır",
        "bilgi bulunamadı",
        "bilgi bulunamamıştır",
        "kayıtlarda yer almamaktadır",
        "resmi bölüm belgelerinde yer almamaktadır",
        "belgelerde yer almamıştır",
        "gizlilik ve kişisel veri",
        "kişisel veri koruma ilkelerine göre saklanmaktadır",
        "paylaşılmamaktadır",
        "i do not have access",
        "i cannot provide",
        "cannot disclose",
        "is not disclosed",
        "is not provided",
        "not provided in the available",
        "do not contain any information",
        "does not contain any information",
        "contain no information",
        "do not mention",
        "does not mention",
        "no information about",
        "not available in the official",
        "not available in the department",
    )
    return any(p in head for p in no_info_phrases)


def is_mostly_turkish(text: str) -> bool:
    cleaned = re.sub(r"\bi̇?kü\b|\biku\b|\bi̇?stanbul\s+kültür\b", " ", text.lower())
    tr_chars = sum(1 for c in cleaned if c in "çğıöşü")
    words = set(re.findall(r"[a-zçğıöşü]+", cleaned))
    tr_hits = len(words & {"öğrenci", "öğrencilerin", "yarıyıl", "zorunlu", "saatleri", "yapılmalıdır", "belirtilen", "bölümünde", "kurallara", "çalışma"})
    return tr_chars >= 6 or tr_hits >= 2


EN_WORDS = {
    "what", "which", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "must", "should", "will", "would", "have", "has",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from", "by", "about",
    "under", "before", "after", "and", "or", "not", "this", "that", "these", "my", "me",
    "students", "student", "course", "semester", "credits", "exam", "report", "write",
    "generate", "solve", "tell", "hello", "hi", "translate", "mandatory", "required",
    "minimum", "maximum", "granted", "offered", "worth", "duration", "limit", "won",
}

TR_WORDS = {
    "nedir", "nelerdir", "nasıl", "nasil", "hangi", "kaç", "kac", "kaçtır", "kactir",
    "mi", "mu", "mı", "mü", "midir", "mıdır", "mudur", "müdür", "için", "icin",
    "ve", "veya", "ile", "bu", "bir", "olan", "olarak", "göre", "gore", "kadar",
    "en", "fazla", "az", "staj", "ders", "dersi", "dersleri", "derslerin", "kredi",
    "kredisi", "yarıyıl", "yariyil", "yarıyılında", "mezuniyet", "kuralları", "kurallari",
    "yönetmelik", "yonetmelik", "merhaba", "selam", "almak", "alabilir", "alınabilir",
    "öğrenci", "ogrenci", "öğrencisinin", "bölüm", "bolum", "dönem", "donem", "sınıf",
    "sinif", "numaralı", "numaram", "kimdir", "kim", "benim", "hocam", "danışman",
    "danisman", "danışmanı", "okul", "çevir", "cevir", "ödevim", "odevim", "yaz",
    "başlangıç", "tarihi", "tarihleri", "ücreti", "menüsü", "güncel", "olmalıdır",
    "yapılır", "açılıyor", "başvurabilmek", "şartı", "hakkı", "vardır", "bulunmalıdır",
}


def detect_language(text: str) -> str:
    t_lower = text.lower()

    en_explicit = (
        "ingilizceye", "ingilizce olarak", "ingilizce cevap", "ingilizcesi",
        "in english", "to english", "translate to en",
    )
    tr_explicit = (
        "türkçeye", "turkceye", "türkçe olarak", "turkce olarak",
        "türkçe cevap", "turkce cevap", "in turkish", "to turkish",
    )
    if any(p in t_lower for p in en_explicit):
        return "EN"
    if any(p in t_lower for p in tr_explicit):
        return "TR"

    cleaned = re.sub(r"https?://\S+|\b[a-z0-9._-]+\.(?:edu|com|org|net|tr|gov)(?:\.[a-z]+)?\S*", " ", t_lower)
    cleaned_no_org = re.sub(r"\bi̇?kü\b|\biku\b|\bi̇?stanbul\s+kültür\b", " ", cleaned)

    words = set(re.findall(r"[a-zçğıöşü]+", cleaned_no_org))
    en_score = len(words & EN_WORDS)
    tr_score = len(words & TR_WORDS)

    if en_score >= 2 and en_score > tr_score:
        return "EN"
    if tr_score > en_score:
        return "TR"
    if any(c in cleaned_no_org for c in "çğıöşü"):
        return "TR"
    return "EN" if en_score > 0 else "TR"


def format_history(history: list) -> str:
    lines = []
    for m in history[-2 * HISTORY_TURNS:]:
        role = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role}: {m['content'].strip()}")
    return "\n".join(lines) if lines else "(No previous conversation)"


def resolve_student_no(user_id: str, user_name: str) -> Optional[str]:
    uid = str(user_id or "").strip()
    uname = str(user_name or "").strip()

    if re.fullmatch(r"\d{8,12}", uid):
        return uid

    m = re.search(r"\b\d{8,12}\b", f"{uid} {uname}")
    if m:
        return m.group(0)

    users_data = load_users()
    if uid in users_data:
        st_no = str(users_data[uid].get("student_no", "")).strip()
        if re.fullmatch(r"\d{8,12}", st_no):
            return st_no

    return None


def build_messages(user_message: str, history: list, user_id: str = "", user_name: str = "") -> Tuple[list, List[Document], str]:
    history_text = format_history(history)

    search_query = user_message
    effective_user_message = user_message

    if "yarıyıl" in user_message.lower() and not re.search(r"\b[1-8]\b", user_message):
        hist_sem = re.findall(r"\b([1-8])\s*\.?\s*yarıyıl", history_text.lower())
        if hist_sem:
            search_query = f"{hist_sem[-1]}. yarıyıl {user_message}"

    advisor_keywords = ("danışman", "danisman", "mentör", "mentor", "advisor", "hocam kim", "danışmanım")
    is_advisor_query = any(k in user_message.lower() for k in advisor_keywords)
    msg_has_number = bool(re.search(r"\b\d{8,12}\b", user_message))

    logged_in_student_no = resolve_student_no(user_id, user_name)

    extra_context = ""
    if is_advisor_query and not msg_has_number:
        if logged_in_student_no:
            search_query = f"Okul numaram {logged_in_student_no}. {user_message}"
            effective_user_message = f"Okul numaram {logged_in_student_no}. {user_message}"
            extra_context = (
                f"\n[ACTIVE STUDENT NUMBER: {logged_in_student_no}. The matched advisor record for {logged_in_student_no} "
                f"is provided in <context>. State their Academic Advisor and Mentor clearly!]\n"
            )
        else:
            extra_context = (
                f"\n[IMPORTANT: The user '{user_name}' logged in with a username instead of a 10-digit student number. "
                f"Start with [KAYNAKSIZ] and politely ask them to type their 10-digit student number (e.g., 2100004447) so you can look up their advisor and mentor.]\n"
            )

    docs = retrieve_relevant_docs(search_query)
    lang = detect_language(user_message)

    if lang == "EN":
        lang_instruction = (
            "CRITICAL: Respond ENTIRELY in ENGLISH. Even if the source documents in <context> are in Turkish, "
            "translate and explain the exact rules naturally in ENGLISH ONLY!"
            + extra_context
        )
        user_prompt = (
            f"/no_think\n{effective_user_message}\n\n"
            "[IMPORTANT: Answer STRICTLY in ENGLISH only. Translate any Turkish regulation details into clear English. "
            "Do NOT write doc IDs or a 'Sources:' section.]"
        )
    else:
        lang_instruction = (
            "KRİTİK: Tüm yanıtını YALNIZCA TÜRKÇE olarak yaz. Bağlamda İngilizce belgeler olsa bile "
            "bilgileri doğal bir şekilde Türkçeye çevirerek sun."
            + extra_context
        )
        user_prompt = (
            f"/no_think\n{effective_user_message}\n\n"
            "[ÖNEMLİ: Yanıtını yalnızca TÜRKÇE yaz. Metin içine 'Belge 1', 'Doküman 4' veya kendi 'Kaynak:'/'Kaynak Belge:' listeni yazma.]"
        )

    if docs:
        context_parts = []
        for idx, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            src = meta.get("source", "")
            pg = meta.get("page")
            clean_body = normalize_pdf_text(doc.page_content)
            if src == "aggregated_staff":
                src_label = ", ".join(meta.get("source_files", [])) or "Bölüm Belgeleri"
                context_parts.append(f'<doc id="{idx}" file="{src_label}">\n{clean_body}\n</doc>')
            elif src:
                fname = Path(str(src)).name
                pg_attr = f' page="{int(pg) + 1}"' if pg is not None else ""
                context_parts.append(f'<doc id="{idx}" file="{fname}"{pg_attr}>\n{clean_body}\n</doc>')
            else:
                context_parts.append(f'<doc id="{idx}">\n{clean_body}\n</doc>')

        context_text = "\n\n".join(context_parts)
        sys_text = RAG_PROMPT.format(
            history=history_text,
            context=context_text,
            lang_instruction=lang_instruction,
        )
    else:
        sys_text = GENERAL_PROMPT.format(
            history=history_text,
            lang_instruction=lang_instruction,
        )

    messages = [
        SystemMessage(content=sys_text),
        HumanMessage(content=user_prompt),
    ]
    return messages, docs, lang


# ==========================================================
# 7. CHAINLIT SOHBET OLAYLARI (BAŞLANGIÇ, ÖRNEK SORULAR, AKIŞ)
# ==========================================================
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="📊 AKTS ve Yarıyıl (Sınıf) Hesaplama",
            message="Elektrik-Elektronik Mühendisliği lisans programında tamamlanan AKTS kredi sayısına göre öğrencinin sınıfı ve yarıyılı nasıl belirlenir?",
        ),
        cl.Starter(
            label="📚 3. Yarıyıl Ders Planı",
            message="3. yarıyılda alabileceğim dersler nelerdir?",
        ),
        cl.Starter(
            label="🎓 Bitirme Projesi (EE0891) Koşulları",
            message="EE0891 Bitirme Projesi dersinin AKTS kredisi kaçtır ve bu dersi alabilmek için kaç AKTS tamamlanmış olmalıdır?",
        ),
        cl.Starter(
            label="👨‍🏫 Akademik Danışman Sorgulama",
            message="Benim akademik danışmanım ve mentör hocam kimdir?",
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])
    user = get_active_user()
    if user and getattr(user, "metadata", None) and user.metadata.get("is_new"):
        await cl.Message(
            content=(
                f"👋 Hoş geldiniz **{user.metadata.get('name')}**! Hesabınız otomatik olarak oluşturuldu ve kaydedildi.\n"
                "*(İsterseniz görünen adınızı güncellemek için `/isim Adınız Soyadınız` yazabilirsiniz.)*"
            )
        ).send()


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    history = []
    for step in thread.get("steps", []):
        if step.get("type") == "user_message" and step.get("output"):
            history.append({"role": "user", "content": step["output"]})
        elif step.get("type") == "assistant_message" and step.get("output"):
            history.append({"role": "assistant", "content": strip_trailing_sources_block(step["output"])})
    cl.user_session.set("history", history)


@cl.on_message
async def on_message(message: cl.Message):
    user_text = message.content.strip()
    if not user_text:
        return

    user = get_active_user()

    if user_text.lower().startswith("/isim "):
        new_name = user_text[6:].strip()
        if user and new_name:
            global USERS
            USERS = load_users()
            if user.identifier in USERS:
                USERS[user.identifier]["name"] = new_name
                save_users(USERS)
            await cl.Message(content=f"✅ Görünen adınız **{new_name}** olarak güncellendi ve kaydedildi!").send()
            return

    history = cl.user_session.get("history") or []

    # KATMAN 1: RAG ve LLM öncesinde deterministik Akademik Dürüstlük Kalkanı
    if is_academic_integrity_violation(user_text):
        lang = detect_language(user_text)
        refusal = get_integrity_refusal(lang)
        msg = cl.Message(content=refusal)
        await msg.send()
        try:
            dl = get_data_layer()
            await dl.create_step({
                "id": msg.id,
                "name": "İKÜ Akademik Asistanı",
                "type": "assistant_message",
                "threadId": cl.context.session.thread_id,
                "output": refusal,
            })
        except Exception:
            pass
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": refusal})
        cl.user_session.set("history", history)
        print(f"[Guardrail] Akademik dürüstlük kalkanı devreye girdi: {user_text[:70]}")
        return

    u_id = user.identifier if user else ""
    u_name = user.metadata.get("name", u_id) if (user and getattr(user, "metadata", None)) else u_id

    lc_messages, retrieved_docs, lang = await cl.make_async(build_messages)(user_text, history, u_id, u_name)

    msg = cl.Message(content="")
    await msg.send()

    partial_raw = ""
    last_clean = ""

    async for chunk in llm.astream(lc_messages):
        partial_raw += chunk.content
        cleaned = clean_model_output(partial_raw, is_streaming=True)
        if len(cleaned) > len(last_clean):
            delta = cleaned[len(last_clean):]
            await msg.stream_token(delta)
            last_clean = cleaned

    final_answer = clean_model_output(partial_raw, is_streaming=False)
    pdf_elements: List[cl.Pdf] = []

    # KATMAN 2: Çıktı Emniyet Ağı
    if final_answer and contains_prohibited_output(final_answer):
        final_answer = get_integrity_refusal(lang)
        final_output = final_answer
        print("[Guardrail] Çıktı emniyet ağı yasaklı içerik üretimini engelledi.")
    else:
        if lang == "EN" and final_answer and is_mostly_turkish(final_answer):
            try:
                tr_resp = await llm.ainvoke([
                    SystemMessage(content="Translate the following academic response accurately and naturally into ENGLISH only. Preserve all numbers, course codes, URLs, and rules. Do NOT add any source section or commentary."),
                    HumanMessage(content=f"/no_think\n{final_answer}"),
                ])
                translated = clean_model_output(tr_resp.content, is_streaming=False)
                if translated:
                    final_answer = translated
                    print("[Dil Kalkanı] İngilizce soru için Türkçe yanıt otomatik İngilizceye çevrildi.")
            except Exception as e:
                print(f"[Dil Kalkanı Uyarı] Çeviri geçildi: {e}")

        should_cite = (
            bool(retrieved_docs)
            and bool(final_answer)
            and (NO_INFO_TOKEN not in partial_raw)
            and (NO_SOURCE_TOKEN not in partial_raw)
            and (not is_no_info_response(final_answer))
        )
        if should_cite:
            cited_docs = await cl.make_async(select_answer_sources)(user_text, partial_raw, final_answer, retrieved_docs)
            sources_block, pdf_elements = build_sources_and_elements(cited_docs, lang=lang, max_files=2)
            final_output = final_answer + sources_block
        else:
            final_output = final_answer if final_answer else "⏹️ *(Yanıt durduruldu)*"

    msg.content = final_output
    if pdf_elements:
        msg.elements = pdf_elements
    await msg.update()

    try:
        dl = get_data_layer()
        await dl.create_step({
            "id": msg.id,
            "name": "İKÜ Akademik Asistanı",
            "type": "assistant_message",
            "threadId": cl.context.session.thread_id,
            "output": msg.content,
        })
    except Exception:
        pass

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": final_answer})
    cl.user_session.set("history", history)