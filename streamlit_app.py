import os
import time
import smtplib
import threading
from email.message import EmailMessage

import cv2 as cv
import numpy as np
import streamlit as st
import supervision as sv
from ultralytics import YOLO

# 1. Page Configuration (MUST be the first Streamlit command)
st.set_page_config(page_title="Sentinel", page_icon=":guardsman:", layout="wide")

# 2. Inject CSS to lock video container dimensions
st.markdown("""
    <style>
        .stImage > img {
            max-height: 75vh !important;
            width: 100% !important;
            object-fit: contain !important;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
        }
        .main .block-container {
            max-width: 95% !important;
            padding-top: 1.5rem !important;
            padding-bottom: 1rem !important;
        }
    </style>
""", unsafe_allow_html=True)

st.sidebar.title(":green[Nyagatare] - Sentinel")

# Cache models so they load once into memory
@st.cache_resource
def load_models():
    box_model = YOLO('yolo26n.pt')
    segment_model = YOLO('yolo26n-seg.pt')
    box_model.fuse()
    segment_model.fuse()
    return box_model, segment_model

model, seg_model = load_models()

# ---------------------------------------------------------
# 1. SIDEBAR CONTROLS: Mode, Targets & Confidence
# ---------------------------------------------------------
CLASS_MAPPING = {
    "Human": [0],
    "Car": [2],
    "Bus": [5],
    "Truck": [7],
    "Animal": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
}

selected_targets = st.sidebar.multiselect(
    "Select Targets to Detect",
    options=list(CLASS_MAPPING.keys()),
    default=["Human", "Car", "Truck", "Bus", "Animal"]
)

enable_seg = st.sidebar.checkbox(':blue[Enable Segmentation]', value=False)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=0.25,
    step=0.05
)

target_class_ids = []
for target in selected_targets:
    target_class_ids.extend(CLASS_MAPPING[target])

# ---------------------------------------------------------
# 2. SIDEBAR: EMAIL ALERT SETTINGS & SECRETS CONFIG
# ---------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("📧 Email Alert Settings")
enable_email = st.sidebar.checkbox("Enable Automated Email Alerts", value=False)

secrets_error = None
try:
    default_sender = st.secrets.get("SENDER_EMAIL", "")
    default_password = st.secrets.get("SENDER_PASSWORD", "")
    default_recipient = st.secrets.get("RECIPIENT_EMAIL", "")
    default_smtp_server = st.secrets.get("SMTP_SERVER", "smtp.gmail.com")
    default_smtp_port = int(st.secrets.get("SMTP_PORT", 587))
except Exception as e:
    secrets_error = str(e)
    default_sender = ""
    default_password = ""
    default_recipient = ""
    default_smtp_server = "smtp.gmail.com"
    default_smtp_port = 587

recipient_email = default_recipient
trigger_condition = "Number of Detected Items Increased"
trigger_class = "Human"
cooldown_sec = 15
smtp_server = default_smtp_server
smtp_port = default_smtp_port
sender_email = default_sender
sender_password = default_password

if enable_email:
    if secrets_error:
        st.sidebar.error(f"⚠️ secrets.toml not loaded: {secrets_error}")
    elif not (default_sender and default_password and default_recipient):
        st.sidebar.warning(
            "⚠️ secrets.toml loaded but one or more email keys are empty. "
            "Check .streamlit/secrets.toml is in the working directory."
        )
    else:
        st.sidebar.success("✅ secrets.toml loaded")

    recipient_email = st.sidebar.text_input("Recipient Email", value=default_recipient, placeholder="recipient@example.com")

    trigger_condition = st.sidebar.selectbox(
        "Alert Trigger Rule",
        options=["Number of Detected Items Increased", "Specific Target Class Appeared"]
    )

    if trigger_condition == "Specific Target Class Appeared":
        trigger_class = st.sidebar.selectbox("Trigger Class", options=list(CLASS_MAPPING.keys()))

    cooldown_sec = st.sidebar.number_input("Cooldown (seconds)", min_value=5, max_value=300, value=15)

    with st.sidebar.expander("⚙️ SMTP Server Config"):
        smtp_server = st.text_input("SMTP Server", value=default_smtp_server)
        smtp_port = st.number_input("SMTP Port", value=default_smtp_port)
        sender_email = st.text_input("Sender Email", value=default_sender, placeholder="your_email@gmail.com")
        sender_password = st.text_input("Sender App Password", value=default_password, type="password")

    if st.sidebar.button("📨 Send Test Email"):
        test_ok = True
        test_msg = ""
        try:
            clean_password = sender_password.replace(" ", "")
            with smtplib.SMTP(smtp_server, int(smtp_port), timeout=10) as smtp:
                smtp.starttls()
                smtp.login(sender_email, clean_password)
                test_email = EmailMessage()
                test_email['Subject'] = "SENTINEL - Test Email"
                test_email['From'] = sender_email
                test_email['To'] = recipient_email
                test_email.set_content("This is a test email from Sentinel. If you got this, SMTP auth works.")
                smtp.send_message(test_email)
        except smtplib.SMTPAuthenticationError as e:
            test_ok = False
            test_msg = f"Auth failed (535) — regenerate the Gmail App Password, confirm 2-Step Verification is ON: {e}"
        except smtplib.SMTPException as e:
            test_ok = False
            test_msg = f"SMTP error: {e}"
        except OSError as e:
            test_ok = False
            test_msg = f"Network/connection error — port {smtp_port} may be blocked by your host: {e}"
        except Exception as e:
            test_ok = False
            test_msg = f"Unexpected error: {e}"

        if test_ok:
            st.sidebar.success("✅ Test email sent successfully.")
        else:
            st.sidebar.error(f"❌ Test email failed: {test_msg}")


def send_email_in_background(s_email, s_pass, r_email, server, port, subject, body, image_bytes):
    def _worker():
        try:
            clean_password = s_pass.replace(" ", "")
            msg = EmailMessage()
            msg['Subject'] = subject
            msg['From'] = s_email
            msg['To'] = r_email
            msg.set_content(body)
            msg.add_attachment(image_bytes, maintype='image', subtype='jpeg', filename='sentinel_snapshot.jpg')

            with smtplib.SMTP(server, int(port), timeout=10) as smtp:
                smtp.starttls()
                smtp.login(s_email, clean_password)
                smtp.send_message(msg)
            print("[SENTINEL ALERT] Email successfully dispatched to recipient.")
            st.session_state["last_email_status"] = ("ok", "Email sent successfully.")
        except smtplib.SMTPAuthenticationError as e:
            err = f"Auth failed (535) — check Gmail App Password / 2FA: {e}"
            print(f"[SENTINEL ERROR] {err}")
            st.session_state["last_email_status"] = ("error", err)
        except smtplib.SMTPException as e:
            err = f"SMTP error: {e}"
            print(f"[SENTINEL ERROR] {err}")
            st.session_state["last_email_status"] = ("error", err)
        except OSError as e:
            err = f"Network/connection error (port may be blocked): {e}"
            print(f"[SENTINEL ERROR] {err}")
            st.session_state["last_email_status"] = ("error", err)
        except Exception as e:
            err = f"Failed to send email alert: {e}"
            print(f"[SENTINEL ERROR] {err}")
            st.session_state["last_email_status"] = ("error", err)

    thread = threading.Thread(target=_worker)
    thread.daemon = True
    thread.start()

# ---------------------------------------------------------
# 3. VIDEO SOURCE SELECTION (cloud-friendly: upload or URL/path)
# ---------------------------------------------------------
st.sidebar.subheader("📹 Video Source")
use_camera = st.sidebar.checkbox("🎥 Use Camera (device 0)", value=False)
uploaded_file = st.sidebar.file_uploader("Upload a Video (.mp4)", type=["mp4", "avi", "mov"])
raw_link = st.sidebar.text_input('Or Enter Video Path / Direct URL', placeholder="/path/to/video.mp4")

source = None

if use_camera:
    source = 0

elif uploaded_file is not None:
    # Only re-write the temp file when a NEW upload comes in (by name+size),
    # not on every rerun — avoids redundant disk writes while a widget
    # elsewhere in the sidebar is being adjusted.
    upload_fingerprint = (uploaded_file.name, uploaded_file.size)
    temp_path = "temp_input_video.mp4"

    if st.session_state.get("upload_fingerprint") != upload_fingerprint:
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        st.session_state["upload_fingerprint"] = upload_fingerprint

    source = temp_path

elif raw_link.strip():
    source = raw_link.strip().strip('"').strip("'")

else:
    # Local fallback path — only relevant when running on your own machine,
    # harmless (and skipped) when deployed since the path won't exist there.
    default_video = "/home/baraka/Documents/Kigali kugera Nyagatare byarorohejwe ｜｜ Ihere ijisho ubwiza bw'umuhanda KIGALI_GICUMBI_NYAGATARE.mp4"
    if os.path.exists(default_video):
        source = default_video
    else:
        # Nothing uploaded, no path given, no local fallback file present —
        # default to the camera instead of dead-ending the app.
        source = 0

if source is None:
    st.info("👆 Please upload an `.mp4` video, provide a valid file path, or enable the camera in the sidebar to start Sentinel.")
    st.stop()

if isinstance(source, str) and not os.path.exists(source):
    st.error(f"❌ **File Not Found**: `{source}`\n\nPlease verify the path, or use the uploader / camera instead.")
    st.stop()

if source == 0:
    st.sidebar.caption(
        "🎥 Using webcam (device 0). Note: this only works when Sentinel is running "
        "**locally** — Streamlit Community Cloud containers have no physical camera "
        "and `cv2.VideoCapture(0)` will fail to open there."
    )

st.sidebar.markdown("---")
force_restart = st.sidebar.button("🔄 Restart video from beginning")

if "last_email_status" in st.session_state:
    status, message = st.session_state["last_email_status"]
    if status == "ok":
        st.success(f"📧 {message}")
    else:
        st.error(f"📧 {message}")

# ---------------------------------------------------------
# 4. PERSIST THE VIDEOCAPTURE ACROSS RERUNS
# ---------------------------------------------------------
# Streamlit reruns this whole script top-to-bottom on every widget
# interaction. Without this, a fresh cv.VideoCapture(source) is created
# every rerun, which resets playback to frame 0 and wipes alert state.
# Stashing the capture object + counters in st.session_state means a
# widget change just picks the loop back up where it left off.
need_new_capture = (
    "cap" not in st.session_state
    or st.session_state.get("cap_source") != source
    or force_restart
)

if need_new_capture:
    old_cap = st.session_state.get("cap")
    if old_cap is not None:
        old_cap.release()
    st.session_state["cap"] = cv.VideoCapture(source)
    st.session_state["cap_source"] = source
    st.session_state["prev_total_detected"] = 0
    st.session_state["last_email_timestamp"] = 0

cap = st.session_state["cap"]

# ---------------------------------------------------------
# 5. VIDEO PROCESSING LOOP WITH ALERT ENGINE
# ---------------------------------------------------------
frame_play = st.empty()

if not cap.isOpened():
    st.error('No video found or unable to open source.')
else:
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    mask_annotator = sv.MaskAnnotator()

    prev_time = time.time()
    active_model = seg_model if enable_seg else model

    TARGET_WIDTH = 1280
    TARGET_HEIGHT = 720

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Video playback finished or no frame received.')
            break

        frame = cv.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv.INTER_LINEAR)

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time + 1e-6)
        prev_time = current_time

        results = active_model(frame, conf=conf_threshold)[0]
        detections = sv.Detections.from_ultralytics(results)

        if len(target_class_ids) > 0 and len(detections) > 0:
            class_mask = np.isin(detections.class_id, target_class_ids)
            detections = detections[class_mask]
        elif len(target_class_ids) == 0:
            detections = sv.Detections.empty()

        total_detected = len(detections)

        labels = [
            f"{active_model.names[class_id]} {confidence:.2f}"
            for class_id, confidence in zip(detections.class_id, detections.confidence)
        ]

        annotated_image = frame.copy()

        if enable_seg and detections.mask is not None:
            annotated_image = mask_annotator.annotate(scene=annotated_image, detections=detections)

        annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
        annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)

        h, w, _ = annotated_image.shape
        cv.rectangle(annotated_image, (0, 0), (w, 45), (15, 22, 19), -1)
        cv.line(annotated_image, (0, 45), (w, 45), (16, 185, 129), 2)

        mode_str = "SEGMENTATION" if enable_seg else "DETECTION"
        hud_left = f"SENTINEL | Mode: {mode_str} | District: Nyagatare"
        hud_right = f"FPS: {fps:.1f} | Detected Items: {total_detected}"

        cv.putText(annotated_image, hud_left, (15, 28), cv.FONT_HERSHEY_SIMPLEX, 0.60, (233, 236, 241), 2, cv.LINE_AA)
        cv.putText(annotated_image, hud_right, (w - 380, 28), cv.FONT_HERSHEY_SIMPLEX, 0.60, (16, 185, 129), 2, cv.LINE_AA)

        # ---------------------------------------------------------
        # AUTOMATED EMAIL ALERT ENGINE (state read/written via session_state)
        # ---------------------------------------------------------
        if enable_email and recipient_email and sender_email and sender_password:
            time_since_last_alert = current_time - st.session_state["last_email_timestamp"]

            if time_since_last_alert >= cooldown_sec:
                trigger_alert = False
                alert_reason = ""

                if trigger_condition == "Number of Detected Items Increased":
                    if total_detected > st.session_state["prev_total_detected"]:
                        trigger_alert = True
                        alert_reason = f"Detection count increased from {st.session_state['prev_total_detected']} to {total_detected}."

                elif trigger_condition == "Specific Target Class Appeared":
                    target_ids = CLASS_MAPPING.get(trigger_class, [])
                    if len(detections) > 0 and any(cid in target_ids for cid in detections.class_id):
                        trigger_alert = True
                        alert_reason = f"Target class '{trigger_class}' was detected in frame."

                if trigger_alert:
                    st.session_state["last_email_timestamp"] = current_time
                    st.toast(f"🚨 SENTINEL ALERT: {alert_reason}", icon="📧")

                    _, buffer = cv.imencode('.jpg', annotated_image)
                    image_bytes = buffer.tobytes()

                    email_subject = f"🚨 SENTINEL ALERT - Nyagatare District: {trigger_class if trigger_condition == 'Specific Target Class Appeared' else 'Count Increase'}"
                    email_body = (
                        f"SENTINEL SECURITY ALERT REPORT\n"
                        f"----------------------------------------\n"
                        f"District: Nyagatare\n"
                        f"Trigger Rule: {trigger_condition}\n"
                        f"Reason: {alert_reason}\n"
                        f"Current Detected Objects: {total_detected}\n"
                        f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"----------------------------------------\n\n"
                        f"A high-resolution snapshot with HUD overlays is attached to this email."
                    )

                    send_email_in_background(
                        sender_email, sender_password, recipient_email,
                        smtp_server, smtp_port, email_subject, email_body, image_bytes
                    )

        st.session_state["prev_total_detected"] = total_detected

        rgb_frame = cv.cvtColor(annotated_image, cv.COLOR_BGR2RGB)
        frame_play.image(rgb_frame, channels="RGB", use_container_width=True)

    # NOTE: cap is intentionally NOT released/destroyed here anymore —
    # it lives in st.session_state and must survive across reruns.
    # It only gets released above, in the need_new_capture block,
    # when the source changes or you click "Restart video from beginning".
