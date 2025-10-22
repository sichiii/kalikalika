from flask import Flask, render_template, request, redirect, url_for
import os
import json
import shutil

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['REPORT_FOLDER'] = 'reports'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORT_FOLDER'], exist_ok=True)

# 全域暫存上傳檔名
uploaded_files = {}

@app.route('/')
def index():
    return render_template('index.html')

# ---------------------------
# 上傳護照
# ---------------------------
@app.route('/upload_passport', methods=['GET', 'POST'])
def upload_passport():
    if request.method == 'POST':
        if 'passport' not in request.files:
            return "沒有選擇檔案", 400
        file = request.files['passport']
        if file.filename == '':
            return "沒有選擇檔案", 400
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'passport.jpg')
        file.save(filepath)
        uploaded_files['passport'] = filepath
        return redirect(url_for('upload_selfie'))
    return render_template('upload_passport.html')

# ---------------------------
# 上傳自拍
# ---------------------------
@app.route('/upload_selfie', methods=['GET', 'POST'])
def upload_selfie():
    if request.method == 'POST':
        if 'selfie' not in request.files:
            return "沒有選擇檔案", 400
        file = request.files['selfie']
        if file.filename == '':
            return "沒有選擇檔案", 400
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'selfie.jpg')
        file.save(filepath)
        uploaded_files['selfie'] = filepath

        # 呼叫外部驗證腳本生成 JSON
        # 這裡假設 tesseract1.py 已經存在並可生成 JSON
        os.system(f"python tesseract1.py --passport {uploaded_files['passport']} --selfie {uploaded_files['selfie']}")

        # JSON 路徑
        json_path = os.path.splitext(uploaded_files['passport'])[0] + "_verify_report.json"
        if os.path.exists(json_path):
            shutil.copy(json_path, os.path.join(app.config['REPORT_FOLDER'], 'report.json'))
        return redirect(url_for('result'))
    return render_template('upload_selfie.html')

# ---------------------------
# 顯示結果
# ---------------------------
@app.route('/result')
def result():
    json_path = os.path.join(app.config['REPORT_FOLDER'], 'report.json')
    if not os.path.exists(json_path):
        return "尚未產生報告", 400

    with open(json_path, 'r', encoding='utf-8') as f:
        report = json.load(f)

    # 整體驗證
    overall_pass = report.get('整體驗證結果', False)
    failure_reasons = report.get('failure_reasons', [])

    # 計算通過率：以 MRZ_vs_OCR 比對分數平均
    mrz_vs_ocr = report.get('MRZ_vs_OCR比對分數', {})
    scores = []
    for key in ['surname', 'names', 'number', 'id_number']:
        if key in mrz_vs_ocr:
            scores.append(mrz_vs_ocr[key])
    overall_score = sum(scores) / len(scores) * 100 if scores else 0

    # JSON 格式化字串
    report_json_str = json.dumps(report, indent=2, ensure_ascii=False)

    # 傳給模板
    return render_template(
        'result.html',
        overall_pass=overall_pass,
        failure_reasons=failure_reasons,
        overall_score=overall_score,
        report_json=report_json_str
    )

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5477, debug=True)

