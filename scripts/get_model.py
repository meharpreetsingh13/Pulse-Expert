"""Download the MediaPipe FaceLandmarker model into models/."""
from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
DEST = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"already present: {DEST}")
        return
    urlretrieve(URL, DEST)
    print(f"downloaded {DEST.stat().st_size} bytes -> {DEST}")


if __name__ == "__main__":
    main()
