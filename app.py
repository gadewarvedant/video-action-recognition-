import streamlit as st
import torch
import cv2
from PIL import Image
import torchvision.transforms as transforms
from model import CNN_LSTM

# 🎯 Page config
st.set_page_config(page_title="Action Recognition", layout="centered")

st.title("🎥 Video Action Recognition")
st.markdown("Upload a short video and the model will predict the action.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = CNN_LSTM(num_classes=6)
model.load_state_dict(torch.load("image_01.pth", map_location=device))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

classes = ["walking", "running", "jumping", "boxing", "clapping", "waving"]

# Sidebar
st.sidebar.title("ℹ️ About")
st.sidebar.write("CNN + LSTM based video action recognition system.")
st.sidebar.write("Built using PyTorch and Streamlit.")

uploaded_file = st.file_uploader("📤 Upload Video", type=["mp4", "avi"])

def extract_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    frames = []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total // num_frames, 1)

    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img = transform(img)
        frames.append(img)

        if len(frames) == num_frames:
            break

    cap.release()

    while len(frames) < num_frames:
        frames.append(frames[-1])

    return torch.stack(frames)

# 🎯 Main UI
if uploaded_file:
    with open("temp.mp4", "wb") as f:
        f.write(uploaded_file.read())

    st.video("temp.mp4")

    if st.button("🔍 Predict Action"):
        with st.spinner("Analyzing video..."):
            frames = extract_frames("temp.mp4").unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(frames)
                probs = torch.softmax(outputs, dim=1)
                confidence, pred = torch.max(probs, 1)

        st.success(f"🎯 Predicted Action: **{classes[pred.item()]}**")
        st.info(f"Confidence: {confidence.item()*100:.2f}%")

        # Show all class probabilities
        st.subheader("📊 Class Probabilities")
        for i, cls in enumerate(classes):
            st.write(f"{cls}: {probs[0][i].item()*100:.2f}%")