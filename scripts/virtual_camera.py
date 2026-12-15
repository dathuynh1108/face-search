"""Create a short, loopable Y4M test stream with three fictional views of one face."""

from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "backend" / "tests" / "fixtures" / "synthetic"


def main() -> None:
    target = ROOT / ".local" / "virtual-camera.y4m"
    target.parent.mkdir(exist_ok=True)
    with target.open("wb") as stream:
        stream.write(b"YUV4MPEG2 W640 H480 F12:1 Ip A1:1 C420jpeg\n")
        for number in (13, 14, 15):
            photo = cv2.imread(str(FIXTURES / f"photo-{number:02}.jpg"))
            face = cv2.resize(photo, (480, 480))
            frame = cv2.copyMakeBorder(
                face, 0, 0, 80, 80, cv2.BORDER_CONSTANT, value=(128, 128, 128)
            )
            pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
            stream.write((b"FRAME\n" + pixels) * 3)


if __name__ == "__main__":
    main()
