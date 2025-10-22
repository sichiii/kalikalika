#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
from difflib import SequenceMatcher

import cv2
import numpy as np
import pytesseract
from passporteye import read_mrz
import face_recognition

# ---------------------------
# 門檻設定
# ---------------------------
THRESHOLDS = {
    "mrz_valid_score": 50,
    "surname_sim": 0.8,
    "names_sim": 0.5,
    "number_sim": 0.9,
    "face_similarity": 0.70
}

# ---------------------------
# CLI
# ---------------------------
parser = argparse.ArgumentParser(description="護照與自拍驗證系統 (Tesseract)")
parser.add_argument("--passport", required=True, help="護照圖片路徑")
parser.add_argument("--selfie", required=True, help="自拍照路徑")
args = parser.parse_args()
passport_path = args.passport
selfie_path = args.selfie

# ---------------------------
# 工具函數
# ---------------------------
def safe_json(obj):
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, )):
        return int(obj)
    if isinstance(obj, (np.floating, )):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_json(v) for v in obj]
    return obj

def clean_text_for_compare(s):
    if not s:
        return ""
    s = s.replace('<', ' ').upper()
    s = re.sub(r'[^A-Z0-9\s\-]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def similarity(a, b):
    a_clean = clean_text_for_compare(a)
    b_clean = clean_text_for_compare(b)
    if not a_clean or not b_clean:
        return 0.0
    return SequenceMatcher(None, a_clean, b_clean).ratio()

def extract_passport_number_from_token(tok):
    if not tok:
        return None
    tok = tok.replace('O', '0')
    cand = re.findall(r'[0-9]{6,10}', tok)
    for c in cand:
        if not re.fullmatch(r'\d{4}', c):
            return c
    return None

# ---------------------------
# 1) 讀圖與前處理
# ---------------------------
if not os.path.exists(passport_path) or not os.path.exists(selfie_path):
    raise FileNotFoundError("找不到圖片")

passport_bgr = cv2.imread(passport_path)
selfie_bgr = cv2.imread(selfie_path)
if passport_bgr is None or selfie_bgr is None:
    raise ValueError("圖片讀取失敗")

# 縮放
h_p, w_p = passport_bgr.shape[:2]
if w_p > 1600:
    scale = 1600 / float(w_p)
    passport_bgr = cv2.resize(passport_bgr, (int(w_p*scale), int(h_p*scale)), interpolation=cv2.INTER_AREA)

# 灰階 + 放大 + 去雜訊 + 二值化
gray = cv2.cvtColor(passport_bgr, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
gray = cv2.GaussianBlur(gray, (3,3), 0)
thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 15)

# ---------------------------
# 2) MRZ 解析
# ---------------------------
mrz_obj = None
mrz_data = {}
mrz_valid = False
try:
    mrz_obj = read_mrz(passport_path)
    if mrz_obj:
        mrz_data = mrz_obj.to_dict() or {} 
        if "names" in mrz_data and mrz_data["names"]:
            raw_name = mrz_data["names"]
            cleaned = ''.join(c for c in raw_name if c.isalpha() or c.isspace()).strip()[:12]
            mrz_data["names"] = cleaned
        if "valid_score" in mrz_data:
            mrz_valid = mrz_data.get("valid_score", 0) >= THRESHOLDS["mrz_valid_score"]
        else:
            mrz_valid = bool(mrz_data.get("number") or mrz_data.get("surname"))
except Exception as e:
    mrz_data = {"error": f"mrz parse error: {e}"}
    mrz_valid = False

# ---------------------------
# 3) Tesseract OCR 主體欄位
# ---------------------------
custom_config = r'--oem 3 --psm 11'
ocr_result = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT, config=custom_config)

# 收集主體文字
h_img, w_img = passport_bgr.shape[:2]
main_texts = []
for i, text in enumerate(ocr_result['text']):
    if not text.strip():
        continue
    y = ocr_result['top'][i]
    h_box = ocr_result['height'][i]
    if (y + h_box) <= int(h_img*0.85):  # 排除 MRZ 底部
        main_texts.append(text.strip())

# ---------------------------
# 4) 從 OCR 智慧擷取 surname / names / passport_number
# ---------------------------
ocr_surname = None
ocr_names = None
ocr_passport_number = None

for idx, txt in enumerate(main_texts):
    txt_u = txt.upper().strip()
 
    # 檢查逗號格式，例如 "LIN,"
    if ',' in txt_u:
        left, right = txt_u.split(',', 1)
        if not ocr_surname:
            ocr_surname = clean_text_for_compare(left)
        # 若下一行存在，視為名字
        if idx + 1 < len(main_texts):
            next_line = main_texts[idx + 1].upper().strip()
            # 避免下一行是標題或非文字
            if re.match(r'^[A-Z\s\-]+$', next_line):
                ocr_names = clean_text_for_compare(next_line)
        continue

    # 備用條件: SURNAME, FAMILY NAME
    if re.search(r'\b(SURNAME|FAMILY NAME|LAST NAME)\b', txt_u):
        tokens = re.split(r'[:\s,]+', txt_u)
        for t in tokens:
            if t not in ("SURNAME", "FAMILY", "NAME", "LAST"):
                ocr_surname = clean_text_for_compare(t)
                break
        # 嘗試下一行作為名字
        if idx + 1 < len(main_texts):
            next_line = main_texts[idx + 1].upper().strip()
            if re.match(r'^[A-Z\s\-]+$', next_line):
                ocr_names = clean_text_for_compare(next_line)
        continue
    # passport number
    pn = extract_passport_number_from_token(txt_u)
    if pn and not ocr_passport_number:
        ocr_passport_number = pn

# fallback 若沒抓到名字但 MRZ 有
if not ocr_names and mrz_data.get("names"):
    ocr_names = clean_text_for_compare(mrz_data.get("names"))

# fallback 若沒抓到號碼但 MRZ 有
if not ocr_passport_number and mrz_data.get("number"):
    ocr_passport_number = str(mrz_data.get("number"))

# 嘗試從 OCR 結果中提取身份證號 (格式類似 A123456789)  
ocr_idnumber = None
for txt in main_texts:
    txt_u = txt.upper().strip()
    match = re.search(r'\b[A-Z][0-9]{9}\b', txt_u)
    if match:
        ocr_idnumber = match.group(0)
        break

# 若 MRZ 的 optional_data 中有類似身分證號的欄位
mrz_idnumber = None
if mrz_data.get("personal_number"):
    opt = mrz_data.get("personal_number").replace('<', '').strip()
    # 嘗試擷取格式如 A123456789 或 A1234567890 (前10碼)
    m = re.search(r'[A-Z][0-9]{8,9}', opt)
    if m:
        mrz_idnumber = m.group(0)[:10]  # 只取前10碼

ocr_surname = clean_text_for_compare(ocr_surname) if ocr_surname else None
ocr_names = clean_text_for_compare(ocr_names) if ocr_names else None
ocr_passport_number = clean_text_for_compare(ocr_passport_number) if ocr_passport_number else None

# ---------------------------
# 5) MRZ vs OCR 相似度
# ---------------------------
mrz_surname_val = clean_text_for_compare(mrz_data.get("surname", ""))
mrz_names_val = clean_text_for_compare(mrz_data.get("names", ""))
mrz_number_val = clean_text_for_compare(str(mrz_data.get("number", "")))

sim_surname = similarity(mrz_surname_val, ocr_surname or "")
sim_names = similarity(mrz_names_val, ocr_names or "")
sim_number = similarity(mrz_number_val, ocr_passport_number or "")
sim_idnumber = similarity(mrz_idnumber or "", ocr_idnumber or "")

idnumber_pass = sim_idnumber >= 0.8  # 身分證號幾乎要完全相同

surname_pass = sim_surname >= THRESHOLDS["surname_sim"]
names_pass = sim_names >= THRESHOLDS["names_sim"]
number_pass = sim_number >= THRESHOLDS["number_sim"]

fields_pass = surname_pass and names_pass and number_pass and (idnumber_pass or mrz_idnumber is None)


# ---------------------------
# 6) 人臉比對
# ---------------------------
face_ok = False
face_similarity_pct = None
face_error = None
try:
    enc_passport = face_recognition.face_encodings(passport_bgr)
    enc_selfie = face_recognition.face_encodings(selfie_bgr)
    if not enc_passport:
        # 嘗試右上裁切區域
        h, w = passport_bgr.shape[:2]
        crops = [
            passport_bgr[int(0.05*h):int(0.6*h), int(0.55*w):int(0.98*w)],
            passport_bgr[int(0.05*h):int(0.6*h), int(0.35*w):int(0.75*w)]
        ]
        for c in crops:
            ec = face_recognition.face_encodings(c)
            if ec:
                enc_passport = ec
                break
    if enc_passport and enc_selfie:
        distance = face_recognition.face_distance([enc_passport[0]], enc_selfie[0])[0]
        face_similarity_pct = round((1-distance)*100,2)
        face_ok = (1-distance) >= THRESHOLDS["face_similarity"]
    else:
        face_error = "未偵測到人臉 (passport 或 selfie)"
except Exception as e:
    face_error = str(e)
    face_ok = False

# ---------------------------
# 7) 最終驗證
# ---------------------------
overall_pass = mrz_valid and fields_pass and face_ok

report = {
    "MRZ解析成功": mrz_valid,
    "MRZ資料": safe_json(mrz_data),
    "OCR主體欄候選文字": main_texts,
    "OCR擷取結果": {
        "surname": ocr_surname,
        "names": ocr_names,
        "passport_number": ocr_passport_number,
        "id_number": ocr_idnumber
    },
    "MRZ擷取結果": {
    "surname": mrz_data.get("surname"),
    "names": mrz_data.get("names"),
    "passport_number": mrz_data.get("number"),
    "id_number": mrz_idnumber
    },

    "MRZ_vs_OCR比對分數": {
        "surname": round(sim_surname,3),
        "names": round(sim_names,3),
        "number": round(sim_number,3),
        "id_number": round(sim_idnumber,3)
    },
    "欄位比對通過": {
        "surname_pass": surname_pass,
        "names_pass": names_pass,
        "number_pass": number_pass,
        "id_number_pass": idnumber_pass
    },
    "人臉比對": {
        "passed": face_ok,
        "similarity_percent": face_similarity_pct,
        "error": face_error
    },
    "整體驗證結果": overall_pass,
    "failure_reasons": []
}

if not mrz_valid:
    report["failure_reasons"].append("mrz_invalid")
if not surname_pass:
    report["failure_reasons"].append("surname_mismatch")
if not names_pass:
    report["failure_reasons"].append("names_mismatch")
if not number_pass:
    report["failure_reasons"].append("passport_number_mismatch")
if not face_ok:
    report["failure_reasons"].append("face_mismatch_or_not_found")
if not idnumber_pass and mrz_idnumber:
    report["failure_reasons"].append("id_number_mismatch")

out_path = os.path.splitext(passport_path)[0] + "_verify_report.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(safe_json(report), f, ensure_ascii=False, indent=2)

print(f"✅ 驗證報告已輸出: {out_path}")
print(json.dumps(safe_json(report), ensure_ascii=False, indent=2))
