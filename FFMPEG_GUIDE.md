# Why your saved videos have no sound, and how to fix it (Windows)

The saved result.mp4 only gets the warning sounds if the program ffmpeg is available. (Inside the app the sounds play anyway.)

## Easiest: no admin rights needed
1. Open cmd in the app folder (the one with roadvision_app.py).
2. Run:   `.venv\Scripts\python.exe -m pip install imageio-ffmpeg`   (or `py -3.12 -m pip install imageio-ffmpeg` if you do not use .venv)
3. Start the app again. The header must NOT say "ffmpeg not found". Run a test; the saved video now has sound (a beep/voice only when a warning happens, so a quiet clip stays silent).

## Alternative A: winget (Windows 10/11)
1. cmd:  `winget install Gyan.FFmpeg`
2. Close cmd, open a new one, check:  `ffmpeg -version`  (it prints a version).

## Alternative B: by hand (if winget and pip are blocked)
1. Download "ffmpeg-release-essentials.zip" from https://www.gyan.dev/ffmpeg/builds/
2. Unzip it. Copy the folder to `C:\ffmpeg` so that `C:\ffmpeg\bin\ffmpeg.exe` exists.
   (Or copy just `ffmpeg.exe` into the app folder. The app looks in both places.)
3. Start the app again.

Check: header without "ffmpeg not found", and in cmd `ffmpeg -version` works (not needed for the app if you used the easy way).
