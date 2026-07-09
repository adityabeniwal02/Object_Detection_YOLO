import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from collections import Counter
import tempfile
import cv2

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Object Detection using YOLOv8",
    page_icon="🎯",
    layout="wide"
)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🎯 YOLO Object Detection")

    st.markdown("---")

    st.write("""
Detect objects from images using the YOLOv8 Deep Learning Model.

**Developer:** Aditya Beniwal
""")

    st.markdown("---")

    model_name = st.selectbox(
        "Select Model",
        ["yolov8n.pt", "yolov8s.pt"]
    )

    confidence = st.slider(
        "Confidence Threshold",
        0.10,
        1.00,
        0.25,
        0.05
    )

    st.markdown("---")

    st.info("Upload an image and click Detect Objects.")

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

model = load_model(model_name)

# ---------------- MAIN ----------------

st.title("🎯 Real-Time Object Detection using YOLOv8")

st.write(
    "Upload an image and detect multiple objects using Artificial Intelligence."
)

st.markdown("---")

left_col, right_col = st.columns([2,1])

with left_col:

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg","jpeg","png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

with right_col:

    st.subheader("📋 Detection Summary")

    if uploaded_file:

        if st.button("🚀 Detect Objects", use_container_width=True):

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:

                image.save(tmp.name)

                image_path = tmp.name

            with st.spinner("Detecting Objects..."):

                results = model.predict(
                    image_path,
                    conf=confidence
                )

            boxes = results[0].boxes

            class_names = [
                model.names[int(i)]
                for i in boxes.cls.tolist()
            ]

            counts = Counter(class_names)

            st.metric(
                "Total Objects",
                len(class_names)
            )

            st.markdown("### Objects Found")

            for obj, count in counts.items():

                st.write(f"✅ {obj.title()} : {count}")

            st.markdown("---")

            st.subheader("📊 Detection Details")

            rows = []

            for box in boxes:

                rows.append({

                    "Object":
                    model.names[int(box.cls[0])].title(),

                    "Confidence":
                    f"{float(box.conf[0])*100:.2f}%"

                })

            details = pd.DataFrame(rows)

            st.dataframe(
                details,
                hide_index=True,
                use_container_width=True
            )

            chart = pd.DataFrame(
                counts.items(),
                columns=["Object","Count"]
            )

            st.subheader("📈 Object Distribution")

            st.bar_chart(
                chart.set_index("Object")
            )

# ---------------- RESULT ----------------

if uploaded_file:

    if "results" in locals():

        st.markdown("---")

        st.subheader("🖼 Detection Result")

        result_image = results[0].plot()

        st.image(
            result_image,
            use_container_width=True
        )

        result_rgb = cv2.cvtColor(
            result_image,
            cv2.COLOR_BGR2RGB
        )

        result_pil = Image.fromarray(result_rgb)

        result_pil.save("detected_image.jpg")

        with open(
            "detected_image.jpg",
            "rb"
        ) as file:

            st.download_button(
                "📥 Download Detected Image",
                file,
                file_name="detected_image.jpg",
                mime="image/jpeg",
                use_container_width=True
            )