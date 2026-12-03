## COLMAP 4.2.1
- Download: https://github.com/colmap/colmap/releases (release 4.2.1)
- NVIDIA GPU: `colmap-x64-windows-cuda.zip`
- Unzip, then double-click `COLMAP.bat`

## OpenSfM v0.5.1 (Docker)
- Source: https://github.com/mapillary/OpenSfM/releases/tag/v0.5.1 (commit a591f26)
- Needs WSL + Docker Desktop (keep Docker Desktop open)

```powershell
cd $HOME
git -c core.autocrlf=false clone --recursive --branch v0.5.1 https://github.com/mapillary/OpenSfM.git OpenSfM
cd OpenSfM
docker build -t opensfm -f Dockerfile .
```

- Keep `core.autocrlf=false`, or Windows line endings break it.
- Run commands as `python3 bin/opensfm ...`

## Data
Photos and outputs are stored in Google Drive
