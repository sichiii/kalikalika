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
    "names_sim": 0.6,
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
    # Surname
    if re.search(r'\b(SURNAME|FAMILY NAME|LAST NAME)\b', txt_u):
        tokens = re.split(r'[:\s,]+', txt_u)
        for t in tokens:
            if t not in ("SURNAME", "FAMILY", "NAME", "LAST"):
                ocr_surname = clean_text_for_compare(t)
                break
        continue
    # Given Names
    if re.search(r'\b(GIVEN NAME|GIVEN NAMES|GIVEN)\b', txt_u):
        if idx + 1 < len(main_texts):
            ocr_names = clean_text_for_compare(main_texts[idx+1])
        else:
            ocr_names = clean_text_for_compare(txt)
        continue
    # comma style "SURNAME, GIVEN NAMES"
    if ',' in txt:
        left, right = txt.split(',',1)
        if not ocr_surname:
            ocr_surname = clean_text_for_compare(left.split()[0])
        if not ocr_names:
            ocr_names = clean_text_for_compare(right)
        continue
    # passport number
    pn = extract_passport_number_from_token(txt_u)
    if pn and not ocr_passport_number:
        ocr_passport_number = pn

# fallback MRZ
if not ocr_passport_number and mrz_data.get("number"):
    ocr_passport_number = str(mrz_data.get("number"))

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

surname_pass = sim_surname >= THRESHOLDS["surname_sim"]
names_pass = sim_names >= THRESHOLDS["names_sim"]
number_pass = sim_number >= THRESHOLDS["number_sim"]

fields_pass = surname_pass and names_pass and number_pass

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
        "passport_number": ocr_passport_number
    },
    "MRZ_vs_OCR比對分數": {
        "surname": round(sim_surname,3),
        "names": round(sim_names,3),
        "number": round(sim_number,3)
    },
    "欄位比對通過": {
        "surname_pass": surname_pass,
        "names_pass": names_pass,
        "number_pass": number_pass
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

out_path = os.path.splitext(passport_path)[0] + "_verify_report.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(safe_json(report), f, ensure_ascii=False, indent=2)

print(f"✅ 驗證報告已輸出: {out_path}")
print(json.dumps(safe_json(report), ensure_ascii=False, indent=2))
