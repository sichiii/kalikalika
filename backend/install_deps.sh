#!/bin/bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-eng build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev libboost-all-dev ffmpeg imagemagick
#!/bin/bash
# ==============================================
# 🧰 eKYC Passport Verification Environment Fix
# ==============================================

echo "=============================================="
echo "🔧 Step 1: 修復 zsh 歷史紀錄（若有損壞）"
echo "=============================================="
if grep -q "corrupt" ~/.zsh_history 2>/dev/null; then
    mv ~/.zsh_history ~/.zsh_history_bad
    strings ~/.zsh_history_bad > ~/.zsh_history
    fc -R ~/.zsh_history
    echo "✅ 已修復 .zsh_history"
else
    echo "✅ 未偵測到歷史檔損壞"
fi

echo
echo "=============================================="
echo "🐍 Step 2: 建立 / 啟動虛擬環境"
echo "=============================================="
cd ~/ekyc/backend || exit 1
if [ ! -d "venv" ]; then
    echo "🔧 建立虛擬環境..."
    python3 -m venv venv
fi
source venv/bin/activate
echo "✅ venv 已啟動"

echo
echo "=============================================="
echo "📦 Step 3: 安裝所需依賴套件"
echo "=============================================="
pip install --upgrade pip setuptools wheel

# 安裝主要依賴
pip install flask opencv-python face_recognition easyocr passporteye numpy
pip install "paddleocr>=2.7.0" "paddlepaddle==2.5.2"

# 若有 requirements.txt 就一起安裝
if [ -f requirements.txt ]; then
    echo "📄 偵測到 requirements.txt，開始安裝..."
    pip install -r requirements.txt
fi

echo
echo "========================================"
echo "🧪 Step 4: 檢查套件是否成功安裝"
echo "=============================================="
pip list | grep -E "flask|opencv|face_recognition|easyocr|passporteye|paddleocr|paddlepaddle"

echo
echo "=============================================="
echo "🚀 Step 5: 啟動 eKYC 服務測試e
echo "=============================================="
if [ -f app.py ]; then
    echo "執行 Flask 應用程式..."
    python app.py
else
    echo "⚠️ 找不到 app.py，請確認檔案存在於 backend 資料夾中。"
fi

echo
echo "=============================================="
echo "✅ 所有步驟完成！"
echo "=============================================="
