import fitz
import os

def extract_text_from_pdf(pdf_path):
    """
    Extract raw text from a single PDF resume.
    Returns empty string if extraction fails or too little text found.
    """
    try:
        doc = fitz.open(pdf_path)
        full_text = ""

        for page in doc:
            full_text += page.get_text()

        doc.close()

        # Less than 50 chars = scanned image PDF, skip it
        if len(full_text.strip()) < 50:
            return ""

        return full_text.strip()

    except Exception:
        return ""


def load_resumes_from_folders(base_path, categories):
    """
    Load all PDF resumes from given category folders.
    Returns list of dicts: [{filename, category, raw_text}]
    """
    resumes = []
    failed = 0

    for category in categories:
        folder_path = os.path.join(base_path, category)

        if not os.path.exists(folder_path):
            print(f"WARNING: Folder not found: {folder_path}")
            continue

        pdf_files = [f for f in os.listdir(folder_path)
                     if f.endswith('.pdf')]
        print(f"\nProcessing {category}: {len(pdf_files)} PDFs found")

        for pdf_file in pdf_files:
            pdf_path = os.path.join(folder_path, pdf_file)
            text = extract_text_from_pdf(pdf_path)

            if text:
                resumes.append({
                    'filename': pdf_file,
                    'category': category,
                    'raw_text': text
                })
            else:
                failed += 1

    print(f"\n{'='*40}")
    print(f"Successfully extracted: {len(resumes)} resumes")
    print(f"Failed/skipped:         {failed} resumes")
    print(f"{'='*40}")

    return resumes


if __name__ == '__main__':
    test_folder = 'data/resumes/INFORMATION-TECHNOLOGY'

    if os.path.exists(test_folder):
        pdfs = [f for f in os.listdir(test_folder)
                if f.endswith('.pdf')]

        if pdfs:
            test_path = os.path.join(test_folder, pdfs[0])
            print(f"Testing with: {pdfs[0]}")

            text = extract_text_from_pdf(test_path)

            if text:
                print(f"SUCCESS: Extracted {len(text.split())} words")
                print(f"\nFirst 500 characters:")
                print(text[:500])
            else:
                print("FAILED: Could not extract text")