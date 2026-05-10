import os
import requests

def download_sample_financial_report():
    """
    Downloads a large sample PDF (e.g., an SEC 10-K report) to be used as
    the base for generating 10K+ document chunks.
    """
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    # We will use Apple's 2023 10-K filing as an example massive financial document.
    # We host a reliable generic PDF version link for the sample.
    sample_pdf_url = "https://s2.q4cdn.com/470004039/files/doc_financials/2023/q4/AAPL-10-K-Q4-2023.pdf"
    
    file_path = os.path.join(data_dir, "AAPL-10-K-2023.pdf")
    
    if os.path.exists(file_path):
        print(f"[INFO] Sample data already exists at {file_path}")
        return
        
    print(f"[INFO] Downloading sample financial report from {sample_pdf_url}...")
    try:
        response = requests.get(sample_pdf_url, stream=True)
        response.raise_for_status()
        
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[SUCCESS] Downloaded to {file_path}")
    except Exception as e:
        print(f"[ERROR] Failed to download sample report: {e}")

if __name__ == "__main__":
    download_sample_financial_report()
