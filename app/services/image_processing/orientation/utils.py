import platform
import os
from shutil import which
import pytesseract


def configure_tesseract():
    if platform.system() == "Windows":
        win_path = r"C:\Users\Wissen\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
        if os.path.exists(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path
        else:
            raise FileNotFoundError("Tesseract not found at expected Windows path.")
    else:
        if which("tesseract") is None:
            raise EnvironmentError("Install tesseract with: sudo apt install tesseract-ocr")
