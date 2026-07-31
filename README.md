# CODE-MUSKETEERS - SignBridge AI

SRM IST HACKATHON

Real-time Sign Language-to-Speech prototype for medical/ER environments.

**Current stage:** Steps 1-3 done. Webcam hand tracking + gesture reading + sliding-window noise filter.

## How to run

### Windows
1. Install Python from https://www.python.org/downloads/ (tick "Add python.exe to PATH")
2. Open the project folder in File Explorer
3. **Double-click `run.bat`**
   - If using PowerShell, type: `.\run.bat`

### Mac
1. Install Python from https://www.python.org/downloads/
2. Open Terminal
3. Type: `cd ~/Downloads/CODE-MUSKETEERS` (or wherever you saved it)
4. Type: `bash run.sh`

### First run on any machine
The script automatically:
- creates a private Python environment (`.venv`)
- installs the required libraries
- downloads the AI hand model
- starts the camera

## Using the app
- Hold your hand up to see the green skeleton
- Open hand = **HELP REQUESTED** | Fist = **FIST** | shows finger count
- Press `q` (or close the terminal) to quit
- The sliding-window buffer (~1/3 second) filters flicker, so gestures only register when held steady

## Files
| File | What it is |
|---|---|
| `hand_tracker.py` | The app |
| `run.bat` | Windows launcher (double-click) |
| `run.sh` | Mac/Linux launcher (bash run.sh) |
| `requirements.txt` | Python libraries |
| `hand_landmarker.task` | Google's AI hand model |

## Team rules
- NEVER commit or push secrets: `.env`, keys, certificates - `.gitignore` blocks them automatically.
