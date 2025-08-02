# import the necessary packages
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from imutils.video import VideoStream
import numpy as np
import imutils
import time
import cv2
import os

def detect_and_predict_mask(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]
    # construct a blob from the image for face detection
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224),
                                 (104.0, 177.0, 123.0))

    faceNet.setInput(blob)
    detections = faceNet.forward()

    faces = []
    locs = []
    preds = []

    # loop over detections
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        # filter weak detections
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # ensure bounding boxes are within frame dimensions
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)

            # extract face ROI, convert color, resize, preprocess
            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue  # skip if no face ROI found (sometimes happens)

            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # only predict if at least one face detected
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    return (locs, preds)


def main():
    # Load face detector model from disk (deploy prototxt and caffemodel)
    prototxtPath = r"face_detector\deploy.prototxt"
    weightsPath = r"face_detector\res10_300x300_ssd_iter_140000.caffemodel"

    if not os.path.isfile(prototxtPath) or not os.path.isfile(weightsPath):
        print("[ERROR] Face detector model files not found.")
        return

    print("[INFO] Loading face detector model...")
    faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)

    # Load mask detector model from disk (assumed to be .h5)
    modelPath = r"mask_detector.h5"
    if not os.path.isfile(modelPath):
        print(f"[ERROR] Mask detector model file '{modelPath}' not found.")
        return

    print("[INFO] Loading face mask detector model...")
    maskNet = load_model(modelPath)

    print("[INFO] Starting video stream...")
    vs = VideoStream(src=0).start()
    time.sleep(2.0)  # allow camera sensor to warm up

    while True:
        frame = vs.read()
        frame = imutils.resize(frame, width=400)

        locs, preds = detect_and_predict_mask(frame, faceNet, maskNet)

        for (box, pred) in zip(locs, preds):
            (startX, startY, endX, endY) = box
            (mask, withoutMask) = pred

            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

            label_text = f"{label}: {max(mask, withoutMask) * 100:.2f}%"

            cv2.putText(frame, label_text, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

        cv2.imshow("Face Mask Detector", frame)
        key = cv2.waitKey(1) & 0xFF

        # Quit on 'q'
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    vs.stop()


if __name__ == "__main__":
    main()
