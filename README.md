# Traffic Surveillance System

Detects, tracks and counts vehicles in recorded traffic video using YOLOv8 and ByteTrack.

For each video, the system draws bounding boxes and live counts on the frames, then saves an annotated video and a count report.

## What it does

- Detects bicycles, motorcycles, cars, buses and trucks with YOLOv8n.
- Tracks each vehicle across frames with ByteTrack, so it is not counted twice at the same line.
- Counts vehicles IN and OUT as they cross two horizontal lines.
- Groups counts into 2-wheeler, 4-wheeler and heavy vehicle.
- Ignores vehicles outside a region of interest that you can set.
- Saves results as JSON, CSV and a bar chart.
- Stops safely on Ctrl+C and keeps the partial output video.

## Test runs

Run on a CPU, with no GPU. Figures are from `logs/traffic_surveillance.log`.

| Video | Resolution | Frames | Average speed | Line crossings counted |
|---|---|---|---|---|
| 2.mp4 | 768 × 432 | 524 | 14.4 FPS | 65 |
| 3.mp4 | 768 × 432 | 460 | 14.4 FPS | 37 |
| 4.mp4 | 898 × 506 | 616 | 13.8 FPS | 32 |
| 5.mp4 | 1920 × 1080 | 300 | 11.7 FPS | 1 |

These counts have not been checked against a manual count.

## How to run

```bash
git clone https://github.com/Gaurav-dev-24/Traffic-Survellience.git
cd Traffic-Survellience
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Set the input and output videos in `config/global_config.py`.

## Main settings

All settings are in `config/global_config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `INPUT_VIDEO_PATH` | `input_video/5.mp4` | Video to process |
| `OUTPUT_VIDEO_PATH` | `output_video/5.mp4` | Annotated video to save |
| `CONFIDENCE_THRESHOLD` | `0.40` | Minimum detection confidence |
| `ROI_POLYGON_POINTS` | 1280 × 720 area | Region to monitor |
| `ENTRY_LINE_COORDS` | y = 360 | First counting line |
| `EXIT_LINE_COORDS` | y = 560 | Second counting line |

## Project structure

```
config/      Settings and ByteTrack configuration
core/        Model loading, detection and tracking
logic/       Region filter, line counting, vehicle categories
pipeline/    Video reading, frame processing, video writing, reports
utils/       Logging and safe shutdown
main.py      Entry point
```

## Limitations

- The region and counting lines are set for 1280 × 720 video. Adjust them for other sizes: on 768 × 432 video, the second line falls outside the frame.
- It works on recorded video files, not live cameras.
- It uses the standard pre-trained YOLOv8n weights, with no custom training.

The original build specification is in `Agentic_AI_Prompt.md`.

## Author

Gaurav Jangid
