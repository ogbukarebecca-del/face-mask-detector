import os
import json
import av
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase


FINAL_MODEL_PATH = "face_mask_detector_final.keras"
CLASS_INDICES_PATH = "class_indices.json"
PROTOTXT_PATH = "deploy.prototxt"
WEIGHTS_PATH = "res10_300x300_ssd_iter_140000.caffemodel"

@st.cache_resource
def load_mask_model():
    model = load_model(FINAL_MODEL_PATH, compile=False)
    with open(CLASS_INDICES_PATH) as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}
    return model, idx_to_class

model, idx_to_class = load_mask_model()


if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(WEIGHTS_PATH):
    st.error("⚠️ Face detector files not found! Make sure deploy.prototxt and caffemodel are in the folder.")
    st.stop()

face_net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, WEIGHTS_PATH)


st.title("Real-time Face Mask Detection")
st.write("Detects **With Mask**, **Without Mask**, and **Incorrect Mask**. Press start to activate your camera.")

CONF_THRESHOLD = 0.3
INCORRECT_WARNING = True


class MaskDetection(VideoTransformerBase):
    def transform(self, frame: av.VideoFrame) -> np.ndarray:
        image = frame.to_ndarray(format="bgr24")
        (h, w) = image.shape[:2]

        # detect faces
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < 0.5:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            
            startX = max(0, startX - 10)
            startY = max(0, startY - 10)
            endX = min(w, endX + 10)
            endY = min(h, endY + 10)

            face = image[startY:endY, startX:endX]
            if face.size == 0:
                continue

           
            face_resized = cv2.resize(face, (224, 224))
            face_input = np.expand_dims(face_resized, axis=0) / 255.0

            
            pred = model.predict(face_input, verbose=0)
            label_idx = np.argmax(pred)
            label = idx_to_class[label_idx]
            conf = pred[0][label_idx]

           
            if conf < CONF_THRESHOLD:
                label_text = "Uncertain"
                color = (255, 255, 0)  
            else:
                label_text = f"{label}: {conf*100:.1f}%"
                if label == "with_mask":
                    color = (0, 255, 0) 
                elif label == "without_mask":
                    color = (0, 0, 255)  
                else:  
                    color = (0, 255, 255)  
                    if INCORRECT_WARNING:
                        cv2.putText(image, "PLEASE ADJUST MASK!",
                                    (startX, startY - 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)
            cv2.putText(image, label_text, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return image

webrtc_streamer(
    key="mask-detection",
    video_transformer_factory=MaskDetection,
    media_stream_constraints={"video": True, "audio": False}  
)
