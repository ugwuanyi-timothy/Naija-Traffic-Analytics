import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import cv2 as cv
import tempfile
from ultralytics import YOLO

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Nigerian Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)

MODEL_PATH = Path(__file__).resolve().parent/"models"/"best.pt"
@st.cache_resource
def load_yolo_model(model_path, model_version):
    return YOLO(model_path)

# -----------------------------------
# CUSTOM STYLING
# -----------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101820;
    color: #F1F5F9;
}

[data-testid="stMetric"] {
    background-color: #1D2A35;
    border: 1px solid #344653;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #AAB8C2;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background-color: #17232D;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD REPORTS
# -----------------------------------

report_path = Path.home() / "Desktop" / "traffic_reports"

# Use newly uploaded video records when available
if "video_records" in st.session_state:

    records = st.session_state["video_records"]

else:

    records = pd.read_csv(
        report_path / "vehicle_records.csv"
    )

# Calculate traffic volume per minute
if not records.empty:

    minute_data = (
        records.groupby("Minute")
        .size()
        .reset_index(name="Total Vehicles")
    )

else:

    minute_data = pd.DataFrame(
        columns=["Minute", "Total Vehicles"]
    )
# -----------------------------------
# SIDEBAR FILTERS
# -----------------------------------

st.sidebar.title("🚦 Traffic Controls")
st.sidebar.markdown("Filter the traffic records below.")

vehicle_options = sorted(records["Vehicle"].dropna().unique())

selected_vehicles = st.sidebar.multiselect(
    "Vehicle Category",
    options=vehicle_options,
    default=vehicle_options
)

direction_options = ["All", "Upward", "Downward"]

selected_direction = st.sidebar.selectbox(
    "Traffic Direction",
    direction_options
)

filtered_records = records[
    records["Vehicle"].isin(selected_vehicles)
].copy()

if selected_direction != "All":
    filtered_records = filtered_records[
        filtered_records["Direction"] == selected_direction
    ]

# -----------------------------------
# HEADER
# -----------------------------------

st.title("🚦 Nigerian Traffic Analytics")
st.markdown(
    "Vehicle detection, tracking and traffic flow monitoring "
    "powered by YOLOv8 and ByteTrack."
)

st.divider()

# -----------------------------------
# TRAFFIC OVERVIEW
# -----------------------------------

st.subheader("Traffic Overview")

total_vehicles = len(filtered_records)

vehicle_counts = filtered_records["Vehicle"].value_counts()
direction_counts = filtered_records["Direction"].value_counts()

keke_count = vehicle_counts.get("keke", 0)
upward_count = direction_counts.get("Upward", 0)
downward_count = direction_counts.get("Downward", 0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Vehicles", f"{total_vehicles:,}")
col2.metric("Keke Detected", f"{keke_count:,}")
col3.metric("Upward Traffic", f"{upward_count:,}")
col4.metric("Downward Traffic", f"{downward_count:,}")

st.divider()

# -----------------------------------
# VEHICLE ANALYSIS
# -----------------------------------

st.subheader("Vehicle Analysis")

col1, col2 = st.columns(2)

with col1:
    if not filtered_records.empty:
        vehicle_df = vehicle_counts.reset_index()
        vehicle_df.columns = ["Vehicle", "Count"]

        fig = px.bar(
            vehicle_df,
            x="Vehicle",
            y="Count",
            color="Vehicle",
            text="Count",
            title="Vehicle Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor="#101820",
            plot_bgcolor="#1D2A35"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No vehicle records match these filters.")

with col2:
    if not filtered_records.empty:
        direction_df = direction_counts.reset_index()
        direction_df.columns = ["Direction", "Vehicles"]

        fig = px.pie(
            direction_df,
            names="Direction",
            values="Vehicles",
            hole=0.5,
            title="Traffic by Direction"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#101820",
            plot_bgcolor="#1D2A35"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No directional records to display.")

st.divider()

# -----------------------------------
# TRAFFIC VOLUME PER MINUTE
# -----------------------------------

st.subheader("Traffic Volume Per Minute")

fig = px.line(
    minute_data,
    x="Minute",
    y="Total Vehicles",
    markers=True,
    title="Vehicles Passing Per Minute"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#101820",
    plot_bgcolor="#1D2A35",
    xaxis_title="Video Time (Minutes)",
    yaxis_title="Number of Vehicles"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -----------------------------------
# VEHICLE RECORDS
# -----------------------------------

st.subheader("Vehicle Crossing Records")

st.caption(
    f"Showing {len(filtered_records):,} records"
)

st.dataframe(
    filtered_records,
    use_container_width=True,
    hide_index=True
)

csv_data = filtered_records.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Records",
    data=csv_data,
    file_name="filtered_vehicle_records.csv",
    mime="text/csv"
)

st.success("Traffic analytics dashboard loaded successfully.") #---------------------------------------------------------------------------------------


def process_traffic_video(
    best_model,
    input_path,
    output_path,
    confidence,
    processing_width
):

    # ----------------------------------------
    # 1. Open and validate input video
    # ----------------------------------------

    cap = cv.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video.")

    fps = cap.get(cv.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    # Validate video dimensions before calculations
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    # Validate processing settings
    if processing_width <= 0:
        cap.release()
        raise ValueError("Processing width must be greater than zero.")

    if not 0 < confidence < 1:
        cap.release()
        raise ValueError("Confidence must be between 0 and 1.")

    # ----------------------------------------
    # 2. Calculate processing dimensions
    # ----------------------------------------

    scale = min(1.0, processing_width / width)

    processing_width_actual = max(1, int(width * scale))
    processing_height = max(1, int(height * scale))

    # ----------------------------------------
    # 3. Create output video writer
    # ----------------------------------------

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv.VideoWriter_fourcc(*"mp4v")

    writer = cv.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create processed video.")

    # ----------------------------------------
    # 4. Initialize traffic counting variables
    # ----------------------------------------

    line_y = processing_height // 2

    previous_positions = {}
    counted_ids = set()
    traffic_records = []

    class_names = best_model.names

    if isinstance(class_names, dict):
        names = class_names.values()
    else:
        names = class_names

    upward_counts = {
        name: 0 for name in names
    }

    downward_counts = {
        name: 0 for name in names
    }

    frame_number = 0

    # ----------------------------------------
    # 5. Create progress bar
    # ----------------------------------------

    progress = st.progress(
        0.0,
        text="Processing traffic video..."
    )

    try:

        # ----------------------------------------
        # 6. Process video frame by frame
        # ----------------------------------------

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            # --------------------------------
            # 7. Resize frame for faster inference
            # --------------------------------

            if (
                frame.shape[1] != processing_width_actual
                or frame.shape[0] != processing_height
            ):

                processing_frame = cv.resize(
                    frame,
                    (processing_width_actual, processing_height),
                    interpolation=cv.INTER_AREA
                )

            else:

                processing_frame = frame

            # --------------------------------
            # 8. YOLO detection and ByteTrack
            # --------------------------------

            results = best_model.track(
                processing_frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                verbose=False
            )

            if not results:
                annotated_frame = processing_frame.copy()
                boxes = None

            else:

                result = results[0]

                annotated_frame = result.plot()

                boxes = result.boxes

            # --------------------------------
            # 9. Extract tracking information
            # --------------------------------

            if boxes is not None and boxes.id is not None:

                track_ids = boxes.id.int().cpu().tolist()

                classes = boxes.cls.int().cpu().tolist()

                coordinates = boxes.xyxy.int().cpu().tolist()

                for track_id, cls_id, box in zip(
                    track_ids,
                    classes,
                    coordinates
                ):

                    x1, y1, x2, y2 = box

                    center_y = (y1 + y2) // 2

                    if isinstance(class_names, dict):
                        vehicle_name = class_names[cls_id]
                    else:
                        vehicle_name = class_names[cls_id]

                    # --------------------------------
                    # 10. Check vehicle movement
                    # --------------------------------

                    if track_id in previous_positions:

                        previous_y = previous_positions[track_id]

                        if track_id not in counted_ids:

                            # Bottom to top
                            if previous_y > line_y >= center_y:

                                upward_counts[vehicle_name] += 1

                                counted_ids.add(track_id)

                                video_seconds = frame_number / fps

                                minute = int(video_seconds // 60) + 1

                                traffic_records.append({
                                    "Minute": minute,
                                    "Vehicle": vehicle_name,
                                    "Direction": "Upward",
                                    "Time (seconds)": round(
                                        video_seconds, 2
                                    )
                                })

                            # Top to bottom
                            elif previous_y < line_y <= center_y:

                                downward_counts[vehicle_name] += 1

                                counted_ids.add(track_id)

                                video_seconds = frame_number / fps

                                minute = int(video_seconds // 60) + 1

                                traffic_records.append({
                                    "Minute": minute,
                                    "Vehicle": vehicle_name,
                                    "Direction": "Downward",
                                    "Time (seconds)": round(
                                        video_seconds, 2
                                    )
                                })

                    # Update vehicle's last known position
                    previous_positions[track_id] = center_y

            # --------------------------------
            # 11. Draw virtual counting line
            # --------------------------------

            cv.line(
                annotated_frame,
                (0, line_y),
                (processing_width_actual, line_y),
                (0, 255, 255),
                2
            )

            # --------------------------------
            # 12. Restore original video resolution
            # --------------------------------

            annotated_frame = cv.resize(
                annotated_frame,
                (width, height),
                interpolation=cv.INTER_LINEAR
            )

            # --------------------------------
            # 13. Write processed frame
            # --------------------------------

            writer.write(annotated_frame)

            frame_number += 1

            # --------------------------------
            # 14. Update progress bar
            # --------------------------------

            if frame_number % 10 == 0:

                if total_frames > 0:

                    progress.progress(
                        min(frame_number / total_frames, 1.0),
                        text=(
                            f"Processing frame "
                            f"{frame_number}/{total_frames}"
                        )
                    )

                else:

                    progress.progress(
                        0.0,
                        text=f"Processed {frame_number} frames..."
                    )

        # Mark processing as complete
        progress.progress(
            1.0,
            text="Video processing completed!"
        )

    finally:

        # --------------------------------
        # 15. Release resources
        # --------------------------------

        cap.release()
        writer.release()
        progress.empty()

    # ----------------------------------------
    # 16. Return traffic results
    # ----------------------------------------

    video_records = pd.DataFrame(
        traffic_records,
        columns=[
            "Minute",
            "Vehicle",
            "Direction",
            "Time (seconds)"
        ]
    )

    return (
        upward_counts,
        downward_counts,
        video_records
    )



# -----------------------------------
# VIDEO DETECTION SECTION
# -----------------------------------

st.divider()

st.header("🎥 Traffic Video Analysis")

st.write(
    "Upload a traffic video to detect, track and count vehicles "
    "using YOLOv8 and ByteTrack."
)

uploaded_video = st.file_uploader(
    "Upload Traffic Video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_video is not None:

    st.video(uploaded_video)

    st.success("Video uploaded successfully!")

    # Save video temporarily to inspect its properties
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(uploaded_video.name).suffix
    ) as temp_video:

        temp_video.write(uploaded_video.getvalue())
        inspection_path = Path(temp_video.name)

    cap = cv.VideoCapture(str(inspection_path))

    fps = cap.get(cv.CAP_PROP_FPS)
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    cap.release()
    inspection_path.unlink(missing_ok=True)

    duration = total_frames / fps if fps > 0 else 0

    st.subheader("Video Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Duration", f"{duration / 60:.2f} minutes")
    col2.metric("Resolution", f"{width} × {height}")
    col3.metric("Frame Rate", f"{fps:.2f} FPS")

    st.subheader("Processing Settings")

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Higher confidence means fewer low-confidence detections."
    )

    processing_width = st.selectbox(
        "Processing Resolution",
        options=[640, 800, 960, 1280],
        index=2,
        help="Lower resolution generally speeds up CPU processing."
    )

    if st.button("Start Vehicle Detection"):

        if not MODEL_PATH.exists():
            st.error("YOLO model not found. Check the models folder.")

        else:
            model_version = MODEL_PATH.stat().st_mtime

            best_model = load_yolo_model(
                str(MODEL_PATH),
                model_version
            )

            st.success("YOLO model loaded successfully!")

            # Save uploaded video temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_input:

                temp_input.write(uploaded_video.getvalue())
                input_path = Path(temp_input.name)

            output_path = Path(tempfile.gettempdir()) / "traffic_output.mp4"

            try:
                with st.spinner("Detecting and tracking vehicles..."):

                    upward_counts, downward_counts, video_records = process_traffic_video(
                        best_model,
                        input_path,
                        output_path,
                        confidence,
                        processing_width
                    )
                st.session_state["video_records"] = video_records.copy()

                st.success("Vehicle detection completed!")

                # Display processed video
                st.subheader("Processed Traffic Video")

                with open(output_path, "rb") as video_file:
                    video_bytes = video_file.read()

                st.video(video_bytes)

                # Display traffic counts
                st.subheader("Traffic Counting Results")

                total_upward = sum(upward_counts.values())
                total_downward = sum(downward_counts.values())
                total_vehicles = total_upward + total_downward

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Vehicles", total_vehicles)
                col2.metric("Upward Traffic", total_upward)
                col3.metric("Downward Traffic", total_downward)

                # Create results table
                result_df = pd.DataFrame({
                    "Vehicle": list(upward_counts.keys()),
                    "Upward": list(upward_counts.values()),
                    "Downward": list(downward_counts.values())
                })

                result_df["Total"] = (
                    result_df["Upward"] + result_df["Downward"]
                )

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Download results
                csv_data = result_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Detection Results",
                    data=csv_data,
                    file_name="detection_results.csv",
                    mime="text/csv"
                )

                st.rerun()

            except Exception as e:
                st.error(f"Video processing failed: {e}")

            finally:
                input_path.unlink(missing_ok=True)


            #st.write("YOLO model loaded successfully.")

            #st.info("Ready to process the uploaded video.")
