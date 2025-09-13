import numpy as np
import cv2
from cvzone.HandTrackingModule import HandDetector
import google.generativeai as genai
from PIL import Image
import streamlit as st

# Streamlit Page Configuration
st.set_page_config(layout="wide")
st.title("Math Problem Solver based on OpenCV and LLM (Google Gemini) ✨")
st.write("""
This project is based on the MediaPipe library, OpenCV, and Generative AI. 
You can write a math equation on the canvas using one finger and send it to the LLM Gemini to receive a response.
🚀 How to interact with the project:
1. Use your finger to write the math equation.
2. Raise all four fingers to send the input to Gemini.
3. Raise all five fingers to erase the canvas.
""")

# Streamlit Layout
column1, column2 = st.columns([2, 1])
with column1:
    frame_window = st.image([])
with column2:
    st.title("Answer")
    output_text = st.subheader("")

# Configure Generative AI API
try:
    genai.configure(api_key="AIzaSyA0WSq2IkP2EoCFX7r_QdCow58ypJrkUmY")
    model = genai.GenerativeModel('gemini-1.5-flash')
except Exception as e:
    st.error(f"Error configuring Generative AI: {e}")

# Initialize Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)  # Height

# Initialize Hand Detector
detector = HandDetector(staticMode=False, maxHands=1, modelComplexity=1, detectionCon=0.7, minTrackCon=0.5)

# Helper Functions
def get_hand_info(img):
    hands, img = detector.findHands(img, draw=False, flipType=True)
    if hands:
        hand1 = hands[0]
        lm_list = hand1["lmList"]
        fingers = detector.fingersUp(hand1)
        return fingers, lm_list
    return None, None

def draw(info, previous_position, canvas):
    if info is None:
        return previous_position, canvas
    fingers, lm_list = info
    current_position = None
    if fingers == [0, 1, 0, 0, 0]:  # Index finger up
        current_position = lm_list[8][0:2]
        if previous_position is None:
            previous_position = current_position
        cv2.line(canvas, tuple(previous_position), tuple(current_position), (255, 0, 255), 10)
    elif fingers == [1, 1, 1, 1, 1]:  # All fingers up
        canvas = np.zeros_like(canvas)
    return current_position, canvas

def send_to_gemini(model, canvas, fingers):
    if fingers == [1, 1, 1, 1, 0]:  # Four fingers up
        try:
            pil_image = Image.fromarray(canvas)
            response = model.generate_content(["solve this math problem", pil_image])
            return response.text if response else "No response from the model."
        except Exception as e:
            return f"Error sending to Gemini: {e}"
    return ""

# Main Loop
previous_position = None
canvas = None
output_result = ""
while cap.isOpened():
    success, img = cap.read()
    if not success:
        st.error("Failed to capture video frame.")
        break

    img = cv2.flip(img, 1)
    if canvas is None:
        canvas = np.zeros_like(img)
    combined_image = img.copy()

    info = get_hand_info(img)
    if info[0] is not None:
        previous_position, canvas = draw(info, previous_position, canvas)
        output_result = send_to_gemini(model, canvas, info[0])

    combined_image = cv2.addWeighted(img, 0.7, canvas, 0.3, 0)
    frame_window.image(combined_image, channels="BGR")
    if output_result:
        output_text.text(output_result)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()