@echo off
setlocal
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

set "NEED_VENV=0"
set "NEED_PIP_UPGRADE=0"
set "PYTHON_SELECTOR=-3.13"

echo [1/4] Python 3.13 kontrol ediliyor...
set "PYTHON_VERSION="
for /f "tokens=2" %%V in ('py %PYTHON_SELECTOR% --version 2^>nul') do set "PYTHON_VERSION=%%V"
set "PYTHON_VERSION_SHORT="
for /f "tokens=1,2 delims=." %%A in ("%PYTHON_VERSION%") do set "PYTHON_VERSION_SHORT=%%A.%%B"

if not "%PYTHON_VERSION_SHORT%"=="3.13" (
    set "PYTHON_SELECTOR="
    for /f "tokens=1" %%V in ('py -0p 2^>nul ^| findstr /R /C:"-V:.*3\.13"') do set "PYTHON_SELECTOR=%%V"
)

set "PYTHON_VERSION="
for /f "tokens=2" %%V in ('py %PYTHON_SELECTOR% --version 2^>nul') do set "PYTHON_VERSION=%%V"
set "PYTHON_VERSION_SHORT="
for /f "tokens=1,2 delims=." %%A in ("%PYTHON_VERSION%") do set "PYTHON_VERSION_SHORT=%%A.%%B"
if not "%PYTHON_VERSION_SHORT%"=="3.13" (
    echo HATA: Python 3.13 bulunamadi.
    echo Python 3.13'u kurun ve Python Launcher'in etkin oldugunu kontrol edin.
    pause
    exit /b 1
)
echo Python Launcher secicisi: %PYTHON_SELECTOR%

if not exist ".venv\Scripts\python.exe" set "NEED_VENV=1"
set "VENV_VERSION="
if exist ".venv\Scripts\python.exe" (
    for /f "tokens=2" %%V in ('".venv\Scripts\python.exe" --version 2^>nul') do set "VENV_VERSION=%%V"
)
set "VENV_VERSION_SHORT="
for /f "tokens=1,2 delims=." %%A in ("%VENV_VERSION%") do set "VENV_VERSION_SHORT=%%A.%%B"
if not "%VENV_VERSION_SHORT%"=="3.13" set "NEED_VENV=1"

if "%NEED_VENV%"=="1" (
    echo [2/4] Python 3.13 sanal ortami olusturuluyor...
    set "NEED_PIP_UPGRADE=1"
    if exist ".venv" (
        echo Python 3.13 olmayan veya calismayan mevcut .venv yenileniyor...
        rmdir /s /q ".venv"
        if exist ".venv" (
            echo HATA: Eski .venv klasoru kaldirilamadi.
            echo Klasorun baska bir program tarafindan kullanilmadigini kontrol edin.
            pause
            exit /b 1
        )
    )
    py %PYTHON_SELECTOR% -m venv .venv
    if errorlevel 1 (
        echo HATA: Python 3.13 sanal ortami olusturulamadi.
        pause
        exit /b 1
    )
)

set "VENV_VERSION="
for /f "tokens=2" %%V in ('".venv\Scripts\python.exe" --version 2^>nul') do set "VENV_VERSION=%%V"
set "VENV_VERSION_SHORT="
for /f "tokens=1,2 delims=." %%A in ("%VENV_VERSION%") do set "VENV_VERSION_SHORT=%%A.%%B"
if not "%VENV_VERSION_SHORT%"=="3.13" (
    echo HATA: .venv Python 3.13 ile calismiyor.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [3/4] pip sanal ortama ekleniyor...
    ".venv\Scripts\python.exe" -m ensurepip --upgrade
    if errorlevel 1 (
        echo HATA: pip sanal ortama eklenemedi.
        pause
        exit /b 1
    )
    set "NEED_PIP_UPGRADE=1"
)

if "%NEED_PIP_UPGRADE%"=="1" (
    echo pip sanal ortamda guncelleniyor...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip
    if errorlevel 1 (
        echo HATA: Sanal ortamdaki pip guncellenemedi.
        echo Internet baglantinizi ve Python 3.13 kurulumunu kontrol edin.
        pause
        exit /b 1
    )
)

echo [3/4] requirements.txt bagimliliklari kontrol ediliyor, eksikler yukleniyor...
if not exist "%PROJECT_DIR%requirements.txt" (
    echo HATA: requirements.txt proje klasorunde bulunamadi.
    echo Beklenen dosya: "%PROJECT_DIR%requirements.txt"
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%PROJECT_DIR%requirements.txt"
if errorlevel 1 (
    echo HATA: Bagimliliklar yuklenemedi.
    echo Internet baglantinizi, requirements.txt dosyasini ve Python 3.13 surumunu kontrol edin.
    pause
    exit /b 1
)

echo [4/4] FiberWatch Python 3.13 ile baslatiliyor...
".venv\Scripts\python.exe" run_fiberwatch.py
if errorlevel 1 (
    echo HATA: FiberWatch baslatilamadi.
    pause
    exit /b 1
)

endlocal
