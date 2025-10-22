# utils/mrz_utils.py
import cv2
from passporteye import read_mrz
import pytesseract
from difflib import SequenceMatcher

pytesseract.pytesseract.tesseract_cmd = "tesseract"

def read_passport(passport_path):
    """
    讀取護照 MRZ 並回傳資料
    """
    mrz_obj = read_mrz(passport_path)
    if not mrz_obj:
        return {}
    return mrz_obj.to_dict()

def ocr_passport(passport_path):
    """
    使用 Tesseract OCR 抓取護照上資料欄位
    回傳 dict
    """
    img = cv2.imread(passport_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray, lang='eng')
    
    # 簡單解析成欄位，這裡你可以根據護照格式自己優化
    lines = text.split("\n")
    data = {"surname": "", "given_names": "", "passport_number": ""}
    for line in lines:
        line = line.strip()
        if line.startswith("Surname") or line.startswith("SURNAME"):
            data["surname"] = line.split(":")[-1].strip()
        elif line.startswith("Given") or line.startswith("GIVEN"):
            data["given_names"] = line.split(":")[-1].strip()
        elif line.lower().startswith("passport"):
            data["passport_number"] = ''.join(filter(str.isalnum, line.split(":")[-1].strip()))
    return data

def compare_mrz_ocr(mrz_data, ocr_data):
    """
    簡單比對 MRZ 與 OCR 的姓名及護照號碼
    回傳 True/False
    """
    if not mrz_data or not ocr_data:
        return False

    def similar(a, b):
        return SequenceMatcher(None, a, b).ratio()

    surname_match = similar(mrz_data.get("surname","").upper(), ocr_data.get("surname","").upper()) > 0.7
    given_match = similar(mrz_data.get("given_names","").upper(), ocr_data.get("given_names","").upper()) > 0.7
    passport_match = mrz_data.get("passport_number","") == ocr_data.get("passport_number","")

    return surname_match and given_match and passport_match
