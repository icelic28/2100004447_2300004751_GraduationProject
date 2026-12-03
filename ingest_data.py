import hashlib
import os
import pickle
import re
import shutil
from pathlib import Path

# Çevrimdışı çalışma ve telemetri kapatma ayarları
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Klasör Yollarını Sabitleme (app.py ile birebir uyumlu)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_DIR = DATA_DIR / "csv_data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
BM25_INDEX_FILE = BASE_DIR / "bm25_retriever.pkl"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 18


def normalize_pdf_text(text: str) -> str:
    """PyPDFLoader'ın boşluksuz yapıştırdığı tablo metinlerini (Ön Koşullar201, 2/8/010) temizler."""
    if not text:
        return ""
    text = re.sub(r"([a-zçğıöşü])([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"([a-zçğıöşü])(\d)", r"\1 \2", text)
    text = re.sub(r"(T/U/L)([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"\b(\d/\d/\d)(\d+)\b", r"\1 \2", text)
    return text


def load_embeddings():
    """Önce yerel önbellekten (çevrimdışı) yükler; önbellekte yoksa çevrimiçi indirir."""
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        print("[Bilgi] Embedding modeli yerel önbellekte bulunamadı, internet üzerinden indiriliyor...")
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_documents():
    documents = []
    pdf_count = 0
    skipped_duplicates = 0
    seen_text_hashes = set()

    # data/ altındaki tüm PDF dosyalarını sıralı ve uzantı büyük/küçük duyarsız oku
    if DATA_DIR.is_dir():
        pdf_files = sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
        for filepath in pdf_files:
            try:
                loader = PyPDFLoader(str(filepath))
                pages = loader.load()
                for page_doc in pages:
                    page_doc.page_content = normalize_pdf_text(page_doc.page_content)

                # Birebir aynı metin içeriğine sahip kopya PDF'leri (ör. '(1).pdf') otomatik atla
                full_text = "\n".join(p.page_content.strip() for p in pages)
                text_hash = hashlib.md5(full_text.encode("utf-8")).hexdigest()
                if full_text and text_hash in seen_text_hashes:
                    skipped_duplicates += 1
                    print(f"[Atlandı - Kopya İçerik] {filepath.name}")
                    continue
                seen_text_hashes.add(text_hash)

                documents.extend(pages)
                pdf_count += 1
                print(f"Yüklendi ({pdf_count}): {filepath.name} ({len(pages)} sayfa)")
            except Exception as e:
                print(f"Hata! {filepath.name} okunamadı: {e}")

    # CSV dosyalarını okuma (isteğe bağlı)
    if CSV_DIR.is_dir():
        csv_files = sorted(p for p in CSV_DIR.glob("*") if p.is_file() and p.suffix.lower() == ".csv")
        for filepath in csv_files:
            try:
                loader = CSVLoader(str(filepath), encoding="utf-8")
                documents.extend(loader.load())
                print(f"Yüklendi (CSV): {filepath.name}")
            except Exception as e:
                print(f"Hata! {filepath.name} okunamadı: {e}")

    return documents, pdf_count, skipped_duplicates


def main():
    print("Veriler okunuyor...")
    raw_documents, pdf_count, skipped_duplicates = load_documents()

    if not raw_documents:
        print(f"Hata: '{DATA_DIR}' klasöründe okunacak PDF veya CSV dosyası bulunamadı!")
        return

    print(
        f"\nToplam {pdf_count} adet benzersiz PDF ({len(raw_documents)} sayfa) hafızaya alındı "
        f"(Atlanan kopya: {skipped_duplicates})."
    )
    print(f"Metinler parçalara ayrılıyor (chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"Toplam {len(chunks)} adet metin parçacığı (chunk) oluşturuldu.")

    # Eski veritabanını temizle (çift kayıt / duplicate oluşumunu engeller)
    if CHROMA_DB_DIR.exists():
        print(f"\nEski '{CHROMA_DB_DIR.name}' klasörü temizleniyor...")
        shutil.rmtree(CHROMA_DB_DIR)

    # 2. Vektör Veritabanını (ChromaDB) Oluşturma ve Kaydetme
    print("Vektör veritabanı (ChromaDB) oluşturuluyor...")
    embeddings = load_embeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DB_DIR),
    )
    print(f"Vektör veritabanı '{CHROMA_DB_DIR}' klasörüne kaydedildi.")

    # 3. Sözcüksel Arama (BM25) İndeksini Oluşturma ve Kaydetme
    print("\nBM25 Sözcüksel Arama indeksi oluşturuluyor...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = TOP_K

    with open(BM25_INDEX_FILE, "wb") as f:
        pickle.dump(bm25_retriever, f)
    print(f"BM25 indeksi '{BM25_INDEX_FILE}' olarak kaydedildi.")

    print("\n--- Tüm Veri İşleme Adımları Başarıyla Tamamlandı! ---")


if __name__ == "__main__":
    main()
