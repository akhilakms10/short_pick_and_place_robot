# Vision-Based Voice-Controlled Pick and Place Robot

## Scope
This is a software-only PyBullet simulation. It does not require a physical robot or webcam.
The simulated objects are placed at predefined coordinates. YOLO/live visual detection is not
part of this minimal version, so describe it as a voice-controlled simulated pick-and-place system
unless you later integrate vision detection.

## Files
- `integrated_robot.py`: main simulation, voice commands, robot movement, objects and tray.
- `requirements.txt`: Python dependencies.
- `README.md`: setup and run instructions.

## Setup (Windows / VS Code)
Open a terminal in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python integrated_robot.py
```

If `py` is unavailable, use `python` instead. If PowerShell blocks activation, you can run
`.venv\Scripts\python.exe -m pip install -r requirements.txt` and
`.venv\Scripts\python.exe integrated_robot.py` without activating.

## Commands
- Say `pick apple`
- Say `pick bottle`
- Say `pick cube`
- Say `stop`, `quit`, or `exit`

Keyboard backup: A = apple, B = bottle, C = cube, Q = quit.

## Notes
- Voice recognition uses Google's speech recognition service and normally requires an internet connection.
- A microphone is needed for voice commands. Keyboard backup is available.
- This is a simplified simulation and grasping is represented using a fixed constraint and a scripted release.
- The robot motion and placement must be tested on your computer before you claim successful results.
