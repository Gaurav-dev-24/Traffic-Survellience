You are a senior Computer Vision Engineer and Python Architect.

Your task is to design and implement a production-grade Traffic Surveillance System using Python 3.13, following PEP8, OOP principles, and modular architecture.

STRICT SCOPE (DO NOT ADD EXTRA FEATURES):
- Perform ONLY vehicle detection, tracking, and counting.
- Focus on ONE SIDE of the road (defined via ROI/lines).
- Ignore all other use cases like speed detection, violations, face recognition, etc.

-----------------------------------
🎯 OBJECTIVE
-----------------------------------
Process a recorded traffic video and:
1. Detect vehicles using YOLO (latest stable version, e.g., YOLOv8 or higher).
2. Track vehicles using a robust tracking algorithm (DeepSORT / ByteTrack preferred).
3. Count vehicles based on direction using two horizontal lines:
   - Entry Line (IN count)
   - Exit Line (OUT count)
4. Filter vehicles only from the ACTIVE SIDE using polygon/line masking.
5. Categorize detected vehicles into:
   - 2 Wheeler → bicycles, bikes, scooters
   - 4 Wheeler → cars, autorickshaw, mini tempo
   - Heavy Vehicle → trucks, buses

-----------------------------------
🧱 SYSTEM ARCHITECTURE
-----------------------------------
The code MUST be modular and separated into the following components:

1. config/
   - global_config.py (ALL global parameters)

2. core/
   - model_loader.py (YOLO loading + validation)
   - tracker.py (tracking algorithm wrapper)
   - detector.py (YOLO inference wrapper)

3. pipeline/
   - frame_capture.py
   - frame_processor.py

4. logic/
   - vehicle_mapper.py (YOLO class → custom category mapping)
   - line_counter.py (IN/OUT logic)
   - roi_filter.py (active side filtering)

5. output/
   - video_writer.py
   - stats_generator.py (final counts + visualization)

6. utils/
   - logger.py (central logging system)
   - kill_switch.py (graceful shutdown)

7. main.py (entry point)

-----------------------------------
⚙️ GLOBAL CONFIGURATION
-----------------------------------
Define ALL parameters in global_config.py:

- MODEL_PATH
- INPUT_VIDEO_PATH
- OUTPUT_VIDEO_PATH
- CONFIDENCE_THRESHOLD
- IOU_THRESHOLD
- FPS (override or auto-detect)
- TRACKER_TYPE
- ROI_POLYGON_POINTS
- ENTRY_LINE_COORDS
- EXIT_LINE_COORDS
- VEHICLE_CLASS_MAPPING (YOLO → category)
- LOG_FILE_PATH

-----------------------------------
🧠 CORE REQUIREMENTS
-----------------------------------

✔ Detection:
- Use YOLO (Ultralytics API preferred)
- Batch/frame inference support
- GPU fallback to CPU

✔ Tracking:
- Use ByteTrack (preferred for production)
- Maintain unique IDs per vehicle

✔ Filtering:
- Apply ROI masking (polygon or bounding box)
- Ignore detections outside active side

✔ Counting Logic:
- Count only when object crosses lines
- Prevent double counting using track ID history
- Maintain:
    - IN count
    - OUT count

✔ Categorization:
Map YOLO classes → categories:
- 2 Wheeler
- 4 Wheeler
- Heavy Vehicle

✔ Visualization:
- Draw bounding boxes
- Draw category labels
- Draw tracking ID
- Draw ROI boundary
- Draw entry/exit lines
- Overlay counts (IN / OUT per category)

-----------------------------------
📊 OUTPUT REQUIREMENTS
-----------------------------------

1. Output Video:
   - Annotated frames
   - Smooth FPS
   - Saved to disk

2. Logs:
   - Structured logging (INFO, ERROR)
   - Frame-level processing logs
   - Detection/tracking events

3. Metrics:
   - Save detection snapshots (optional images)
   - Final JSON or CSV:
     {
       "2_wheeler": {"in": X, "out": Y},
       "4_wheeler": {"in": X, "out": Y},
       "heavy_vehicle": {"in": X, "out": Y}
     }

4. Visualization Charts (optional but preferred):
   - Category-wise counts

-----------------------------------
🛑 KILL SWITCH
-----------------------------------
Implement graceful shutdown:
- Keyboard interrupt (Ctrl+C)
- Ensure:
  - Video writer releases properly
  - Logs are flushed
  - Partial output video is saved

-----------------------------------
🧾 CODING STANDARDS
-----------------------------------
- Python 3.13 compatible
- Strict PEP8 compliance
- Type hints everywhere
- Docstrings (Google style)
- Use dataclasses where applicable
- Avoid global state except config
- Follow SOLID principles

-----------------------------------
📦 DEPENDENCIES
-----------------------------------
- ultralytics
- opencv-python
- numpy
- loguru (or logging module)
- scipy (if needed)
- tracker dependency (ByteTrack / DeepSORT)

-----------------------------------
⚡ PERFORMANCE REQUIREMENTS
-----------------------------------
- Efficient frame processing
- Avoid redundant computations
- Use vectorized operations where possible
- Maintain near real-time performance

-----------------------------------
🧪 VALIDATION
-----------------------------------
- Validate model loading
- Validate video input
- Handle corrupted frames
- Handle empty detections

-----------------------------------
📌 EXPECTED OUTPUT FROM YOU
-----------------------------------
Generate FULL production-ready code:
- All modules
- Proper folder structure
- Clean imports
- Main execution script

DO NOT provide explanations.
ONLY provide code.

Ensure the code is ready to run after installing dependencies.