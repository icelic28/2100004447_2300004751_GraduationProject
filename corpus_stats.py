import hashlib
import re
import unicodedata
from pathlib import Path
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_DIR = DATA_DIR / "csv_data"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def normalize_pdf_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"([a-zçğıöşü])([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"([a-zçğıöşü])(\d)", r"\1 \2", text)
    text = re.sub(r"(T/U/L)([A-ZÇĞİÖŞÜ])", r"\1 \2", text)
    text = re.sub(r"\b(\d/\d/\d)(\d+)\b", r"\1 \2", text)
    return text


def fold(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = s.translate(str.maketrans("çğıöşüÇĞİÖŞÜİ", "cgiosuCGIOSUI"))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def classify_pdf(filename: str) -> str:
    f = fold(filename)
    if any(k in f for k in ("graduation", "bitirme", "template", "ee0800", "ee0891", "ee0890")):
        return "Graduation Project Handbooks & Templates"
    if any(k in f for k in ("staj", "basvuru rehberi", "internship", "industry training", "lab", "laboratuvar")):
        return "Internship & Laboratory Regulations"
    if any(k in f for k in ("dersler", "genelbilgi", "syllabus", "mufredat", "akts", "oryantasyon", "advisor", "mentor", "danisman")):
        return "Course Syllabi & Curriculum Guides"
    return "Academic Calendars & Department Policies"


def main():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    categories = {
        "Graduation Project Handbooks & Templates": {"fmt": "PDF", "count": 0, "pages": 0, "chunks": 0},
        "Course Syllabi & Curriculum Guides": {"fmt": "PDF", "count": 0, "pages": 0, "chunks": 0},
        "Internship & Laboratory Regulations": {"fmt": "PDF", "count": 0, "pages": 0, "chunks": 0},
        "Academic Calendars & Department Policies": {"fmt": "PDF", "count": 0, "pages": 0, "chunks": 0},
        "Structured Course / Faculty Records": {"fmt": "CSV", "count": 0, "pages": 0, "chunks": 0},
    }

    seen_hashes = set()

    print("=== DOSYA BAZLI DAGILIM ===")
    if DATA_DIR.is_dir():
        pdf_files = sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
        for fp in pdf_files:
            pages = PyPDFLoader(str(fp)).load()
            for p_doc in pages:
                p_doc.page_content = normalize_pdf_text(p_doc.page_content)

            full_text = "\n".join(p.page_content.strip() for p in pages)
            h = hashlib.md5(full_text.encode("utf-8")).hexdigest()
            if full_text and h in seen_hashes:
                print(f"  [ATLANDI - KOPYA         ] {fp.name}")
                continue
            seen_hashes.add(h)

            chunks = splitter.split_documents(pages)
            cat = classify_pdf(fp.name)
            categories[cat]["count"] += 1
            categories[cat]["pages"] += len(pages)
            categories[cat]["chunks"] += len(chunks)
            print(f"  [{cat[:24]:24s}] {fp.name:<55s} | {len(pages):3d} sayfa | {len(chunks):4d} chunk")

    if CSV_DIR.is_dir():
        csv_files = sorted(p for p in CSV_DIR.glob("*") if p.is_file() and p.suffix.lower() == ".csv")
        for fp in csv_files:
            rows = CSVLoader(str(fp), encoding="utf-8").load()
            chunks = splitter.split_documents(rows)
            cat = "Structured Course / Faculty Records"
            categories[cat]["count"] += 1
            categories[cat]["pages"] += len(rows)
            categories[cat]["chunks"] += len(chunks)
            print(f"  [CSV                     ] {fp.name:<55s} | {len(rows):3d} satir | {len(chunks):4d} chunk")

    print("\n=== TABLE 3.1 OZETI (WORD'E KOPYALANACAK SAYILAR) ===")
    print(f"{'Document Category':<42s} | {'Fmt':<3s} | {'Count':>5s} | {'Pages/Rows':>10s} | {'Chunks':>6s}")
    print("-" * 80)

    tot_pdf = 0
    tot_csv = 0
    tot_pages = 0
    tot_chunks = 0

    for cat, st in categories.items():
        if st["fmt"] == "PDF":
            tot_pdf += st["count"]
        else:
            tot_csv += st["count"]
        tot_pages += st["pages"]
        tot_chunks += st["chunks"]
        print(f"{cat:<42s} | {st['fmt']:<3s} | {st['count']:>5d} | {st['pages']:>10d} | {st['chunks']:>6d}")

    print("-" * 80)
    print(f"{'Total':<42s} | ALL | {tot_pdf} PDF + {tot_csv} CSV | {tot_pages:>10d} | {tot_chunks:>6d}")


if __name__ == "__main__":
    main()
