"""Generate a synthetic public-domain sample MP4 with scene cuts and audio for testing."""

import argparse
import subprocess
from pathlib import Path


def generate_sample_video(output_path: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Create a 4-second 320x240 H.264/AAC MP4 with two distinct color scenes and tone."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x240:d=2:r=24",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=2:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic sample video.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/samples/sample_4s.mp4"),
        help="Output MP4 path",
    )
    args = parser.parse_args()
    path = generate_sample_video(args.output)
    print(f"Generated sample video at {path}")


if __name__ == "__main__":
    main()
