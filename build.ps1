$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
uv pip install --python .venv/Scripts/python.exe pyinstaller==6.16.0
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller installation failed' }
& .venv/Scripts/python.exe -m PyInstaller --noconfirm --onedir --windowed --name DepthVideo --distpath dist --workpath build --collect-all transformers --collect-all imageio_ffmpeg --recursive-copy-metadata transformers --copy-metadata torch --exclude-module tkinter --exclude-module matplotlib --exclude-module pytest --exclude-module scipy --exclude-module pandas --exclude-module tensorflow --exclude-module jax --exclude-module IPython app.py
if ($LASTEXITCODE -ne 0) { throw 'Application build failed' }
if (Test-Path -LiteralPath models) {
    Copy-Item -LiteralPath models -Destination dist/DepthVideo/models -Recurse -Force
}
Copy-Item -LiteralPath README.md -Destination dist/DepthVideo/README.md -Force
Write-Host 'Portable app: dist/DepthVideo/DepthVideo.exe. Copy the entire DepthVideo folder.'
