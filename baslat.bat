@echo off
chcp 65001 >nul
title İKÜ EE Akademik Yapay Zeka Asistanı (Chainlit)
color 0A

echo ==========================================================
echo   İSTANBUL KÜLTÜR ÜNİVERSİTESİ - EE AKADEMİK ASİSTANI
echo ==========================================================
echo.

cd /d "%~dp0"

echo [1/3] Sanal ortam (venv) aktif ediliyor...
call venv\Scripts\activate

echo [2/3] Tarayici ve Public Link 12 saniye icinde (model yuklenince) acilacak...
start "IKU Public Link (Kapatmayin)" cmd /k "timeout /t 12 >nul & echo Public Link olusturuluyor... & cloudflared tunnel --url http://127.0.0.1:7860 --protocol http2"
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:7860"

echo [3/3] Chainlit sunucusu baslatiliyor, lutfen bekleyin...
echo.
chainlit run app.py --host 127.0.0.1 --port 7860 -h

pause