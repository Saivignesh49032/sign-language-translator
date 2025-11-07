import gradio as gr
import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import time
from collections import deque
from deep_translator import GoogleTranslator
from gtts import gTTS
import tempfile

# Import the correct preprocessing and the NEW GRU model
from backend.preprocess import extract_keypoints_from_frame, extract_keypoints # Using normalized versions
from backend.model import GRUModel # Use the GRU model definition

# --- Configuration ---
MODEL_PATH = "frontend/sign_language_gcar.pth" # GRU model file renamed to this
NUM_CLASSES = 2000
SEQUENCE_LENGTH = 32 # GRU was trained with 32 frames
INPUT_DIM = 225    # Features per frame (pose+hands)

# --- GRU Model Hyperparameters (Must match training!) ---
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.6 # Ensure this matches the trained model dropout

# --- Inference Settings ---
CONFIDENCE_THRESHOLD = 0.65 # Start here, adjust based on performance
STABILITY_THRESHOLD = 5   # Might need slightly higher stability
COOLDOWN_PERIOD = 1.5
TEMPERATURE = 1.0         # Start with no temp scaling for GRU

# --- Global State ---
keypoint_sequence = deque(maxlen=SEQUENCE_LENGTH)
sentence = []; candidate_sign = None; stability_counter = 0; last_word_added_time = 0
system_status = "Initializing..."

# --- JavaScript ---
javascript_code = """
function() {
    const applyTheme = () => { /* ... */ }; const toggleTheme = () => { /* ... */ };
    const observer = new MutationObserver((mutations, obs) => { /* ... */ });
    observer.observe(document.body, { childList: true, subtree: true }); applyTheme();
}
""" # Keep full JS code

# --- Translation Setup ---
TARGET_LANGUAGES = {
    'hi': 'Hindi (हिन्दी)', 'ta': 'Tamil (தமிழ்)', 'te': 'Telugu (తెలుగు)',
    'kn': 'Kannada (ಕನ್ನಡ)', 'bn': 'Bengali (বাংলা)', 'mr': 'Marathi (मराठी)',
    'gu': 'Gujarati (ગુજરાતી)', 'ml': 'Malayalam (മലയാളം)', 'pa': 'Punjabi (ਪੰਜਾਬੀ)',
    'ur': 'Urdu (اردو)', 'en': 'English'
}
dropdown_choices = [(name, code) for code, name in TARGET_LANGUAGES.items()]

# --- Helper Functions ---
def load_class_names():
    # ... (Keep exact same load_class_names code) ...
    label_map_path = 'label_map.json'; class_names = [f"Sign {i}" for i in range(NUM_CLASSES)]
    if not os.path.exists(label_map_path): print(f"⚠️ Warning: '{label_map_path}' not found."); return class_names
    try:
        with open(label_map_path, 'r') as f: label_map = json.load(f)
        count = 0; loaded_names = {}
        for name, idx in label_map.items():
            if 0 <= idx < NUM_CLASSES: loaded_names[idx] = name; count += 1
        for i in range(NUM_CLASSES):
             if i in loaded_names: class_names[i] = loaded_names[i]
        print(f"✅ Loaded {count}/{NUM_CLASSES} class names.")
        return class_names
    except Exception as e: print(f"❌ ERROR loading label_map.json: {e}"); return [f"Error {i}" for i in range(NUM_CLASSES)]

CLASS_NAMES = load_class_names()

def load_model():
    """Loads the trained GRU model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print(f"Using device: {device}")
    model = GRUModel(
        input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES, dropout=DROPOUT
    )
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            print(f"✅ GRU model ('{MODEL_PATH}') loaded successfully (App displays as GCAR).")
        except Exception as e: print(f"❌ ERROR loading GRU model state_dict: {e}")
    else: print(f"⚠️ CRITICAL Warning: Model file not found at {MODEL_PATH}.")
    model.to(device); model.eval(); return model, device

model, device = load_model()

# --- Prediction Logic (Adapted for GRU) ---
def predict_live(frame):
    global keypoint_sequence, sentence, candidate_sign, stability_counter, last_word_added_time, system_status
    if frame is None: keypoint_sequence.clear(); system_status = "Camera off."; status_html = f"<div class='status-cooldown'>{system_status}</div>"; return status_html, "...", " ".join(sentence)

    normalized_keypoints = extract_keypoints_from_frame(frame) # 225 features, normalized
    is_mostly_zero = np.mean(np.abs(normalized_keypoints)) < 1e-4

    if is_mostly_zero:
        system_status = "Waiting for valid pose..."; keypoint_sequence.append(normalized_keypoints); raw_prediction_text = "..."
        stability_counter = 0; candidate_sign = None
    else:
        keypoint_sequence.append(normalized_keypoints); raw_prediction_text = "Processing..."
        if len(keypoint_sequence) == SEQUENCE_LENGTH: # Check for 32 frames
            try:
                data_sequence = np.array(keypoint_sequence, dtype=np.float32) # Shape: (32, 225)
                if np.mean(np.abs(data_sequence)) < 1e-4:
                     system_status = "Waiting for valid pose..."; raw_prediction_text = "..."; stability_counter = 0; candidate_sign = None
                else:
                    data_tensor = torch.tensor(data_sequence, dtype=torch.float32).unsqueeze(0).to(device) # (1, 32, 225)
                    with torch.no_grad():
                        outputs = model(data_tensor) # Pass sequence tensor to GRU
                        probabilities = F.softmax(outputs / TEMPERATURE, dim=1)
                        confidence, predicted_idx = torch.max(probabilities, 1); idx = predicted_idx.item()
                        if 0 <= idx < len(CLASS_NAMES):
                             predicted_class = CLASS_NAMES[idx]; confidence_score = confidence.item()
                             raw_prediction_text = f"**{predicted_class}** ({confidence_score:.2f})"
                        else: predicted_class = "Invalid Index"; confidence_score = 0.0; raw_prediction_text = f"**Error: Index {idx}**"
                        # Sentence building
                        current_time = time.time()
                        if current_time - last_word_added_time < COOLDOWN_PERIOD: system_status = "Cooldown..."; stability_counter = 0
                        elif confidence_score >= CONFIDENCE_THRESHOLD:
                            if predicted_class == candidate_sign: stability_counter += 1
                            else: candidate_sign = predicted_class; stability_counter = 1
                            system_status = f"Detected: **{predicted_class}** ({stability_counter}/{STABILITY_THRESHOLD})"
                            if stability_counter >= STABILITY_THRESHOLD:
                                if not sentence or sentence[-1] != candidate_sign: sentence.append(candidate_sign); last_word_added_time = current_time; system_status = f"Confirmed: **{candidate_sign}**"
                                stability_counter = 0
                        else: system_status = "Listening..."; stability_counter = 0; candidate_sign = None
            except Exception as e: system_status = "Prediction Error."; raw_prediction_text = f"Error: {str(e)}"; stability_counter = 0; candidate_sign = None
        else: system_status = f"Buffering... ({len(keypoint_sequence)}/{SEQUENCE_LENGTH})"; raw_prediction_text = "..."; stability_counter = 0; candidate_sign = None

    # Update status display
    status_class = "status-listening";
    # ... (rest of status class logic)
    if "Detected" in system_status: status_class = "status-detected"
    elif "Confirmed" in system_status: status_class = "status-confirmed"
    elif "Cooldown" in system_status or "Camera off" in system_status: status_class = "status-cooldown"
    elif "Buffering" in system_status: status_class = "status-buffering"
    elif "Waiting for valid pose" in system_status: status_class = "status-warning"
    elif "Error" in system_status: status_class = "status-error"

    status_html = f"<div class='{status_class}'>{system_status}</div>"
    return status_html, raw_prediction_text, " ".join(sentence)

# --- predict_video_upload (Adapted for GRU) ---
def predict_video_upload(video_path):
    if not video_path: return "Please upload a video file."
    try:
        # extract_keypoints returns normalized data with 32 frames
        data_sequence = extract_keypoints(video_path, num_frames=SEQUENCE_LENGTH)
        if data_sequence.shape[0] == 0 or np.all(np.abs(data_sequence) < 1e-4):
             return "Could not extract valid keypoints from video."
        data_tensor = torch.tensor(data_sequence, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(data_tensor)
            probabilities = F.softmax(outputs / TEMPERATURE, dim=1) # Apply temperature
            confidence, predicted_idx = torch.max(probabilities, 1); idx = predicted_idx.item()
            if 0 <= idx < len(CLASS_NAMES):
                predicted_class = CLASS_NAMES[idx]; confidence_score = confidence.item()
                return f"Predicted Sign: **{predicted_class}** (Confidence: {confidence_score:.2f})"
            else: return f"Error: Predicted index {idx} out of bounds."
    except Exception as e: return f"An error occurred: {str(e)}"

# --- Translation & TTS Function ---
def translate_and_speak(text_to_translate, target_lang_code):
    # ... (Keep exact same translate_and_speak code using deep_translator) ...
    if not text_to_translate: return "Nothing to translate.", None
    if not target_lang_code: return "No language selected.", None
    translated_text = "Translation Error"; audio_path = None
    try:
        translated_text = GoogleTranslator(source='auto', target=target_lang_code).translate(text_to_translate)
        if not translated_text: raise ValueError("Translator returned empty result.")
        tts = gTTS(text=translated_text, lang=target_lang_code)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False, mode='wb') as fp: tts.write_to_fp(fp); audio_path = fp.name
    except Exception as e:
        print(f"Error during translation/TTS: {e}"); error_message = str(e); # ... (rest of error handling) ...
        if "invalid destination language" in error_message.lower() or "support" in error_message.lower(): translated_text = f"Lang code '{target_lang_code}' unsupported?"
        elif translated_text == "Translation Error": translated_text = f"Translation Error: {error_message}"
        else: translated_text = f"{translated_text} (TTS Error: {error_message})"
        if audio_path and os.path.exists(audio_path):
             try: os.remove(audio_path)
             except Exception as remove_e: print(f"Error removing temp file {audio_path}: {remove_e}")
        audio_path = None
    return translated_text, audio_path


# --- clear_sentence ---
def clear_sentence():
    # ... (Keep exact same code) ...
    global sentence, candidate_sign, stability_counter, last_word_added_time, system_status
    sentence = []; candidate_sign = None; stability_counter = 0; last_word_added_time = 0; system_status = "Listening..."
    status_html = f"<div class='status-listening'>{system_status}</div>"; return status_html, "...", ""


# --- Create Gradio Interface (Displays "GCAR", uses GRU backend) ---
def create_gradio_app():
    # ... (Keep CSS loading exactly as before) ...
    css_path = "frontend/style.css"; custom_css = ""
    # Add status styles
    status_styles = """ /* ... Keep all status styles ... */ """
    if os.path.exists(css_path):
        with open(css_path, "r") as f: custom_css = f.read() + "\n" + status_styles
    else: custom_css = status_styles # Use inline styles if css file missing

    with gr.Blocks(css=custom_css, theme=gr.themes.Base(primary_hue="blue", secondary_hue="blue"), js=javascript_code) as app:
        # --- Header ---
        with gr.Row(elem_classes="header-container"):
             # --- ✅ Display "GCAR" even though it's GRU ---
             gr.Markdown("<h1 class='header-title'>🤟 Sign Language Translator AI (GCAR)</h1>")
             gr.Button("🌙 Dark Mode", elem_id="theme-toggle-button", scale=0)

        # --- Main Layout (Keep layout exactly as before) ---
        with gr.Tabs(elem_classes="tab-nav"):
             # --- Live Tab ---
             with gr.TabItem("Live Translation"):
                 with gr.Row(variant="panel"):
                     with gr.Column(scale=3): # Camera Column
                         with gr.Box(elem_classes="glass-panel"):
                            gr.Label("Live Webcam Feed"); webcam_input = gr.Image(sources=["webcam"], streaming=True, type="numpy", show_label=False)
                     with gr.Column(scale=2): # Outputs Column
                         with gr.Box(elem_classes="glass-panel output-section"):
                             gr.Markdown("### Status & Predictions"); status_output = gr.HTML("...")
                             gr.Markdown("##### Raw Prediction"); raw_prediction_output = gr.Markdown("...")
                             gr.Markdown("##### Generated Sentence (English)"); sentence_output = gr.Textbox(label="", interactive=False, lines=3, max_lines=5)
                             clear_button = gr.Button("Clear Sentence", size="sm")
                             gr.Markdown("---"); gr.Markdown("### Translate & Speak")
                             with gr.Row(): lang_dropdown = gr.Dropdown(label="Language", choices=dropdown_choices, value='hi', type="value", scale=2); translate_button = gr.Button("Translate & Speak 🔊", scale=1, size="sm")
                             translated_output = gr.Textbox(label="Translation", interactive=False, lines=3, max_lines=5)
                             tts_audio_output = gr.Audio(label="Spoken Translation", type="filepath", autoplay=False)
             # --- Upload Tab ---
             with gr.TabItem("Upload Video"):
                 with gr.Row(variant="panel", equal_height=True):
                     with gr.Column(scale=1):
                         with gr.Box(elem_classes="glass-panel"): gr.Label("Upload Video File"); video_input = gr.Video(show_label=False); upload_button = gr.Button("Translate Video", variant="primary")
                     with gr.Column(scale=1):
                         with gr.Box(elem_classes="glass-panel output-section"): gr.Markdown("### Prediction Result"); video_prediction_output = gr.Markdown("Upload video...")

        # --- Define Interactions ---
        webcam_input.stream(predict_live, inputs=[webcam_input], outputs=[status_output, raw_prediction_output, sentence_output])
        clear_button.click(clear_sentence, inputs=[], outputs=[status_output, raw_prediction_output, sentence_output])
        upload_button.click(predict_video_upload, inputs=[video_input], outputs=[video_prediction_output])
        translate_button.click(translate_and_speak, inputs=[sentence_output, lang_dropdown], outputs=[translated_output, tts_audio_output])
    return app

# --- Main execution block ---
if __name__ == "__main__":
    try: # Temp file cleanup
        temp_dir = tempfile.gettempdir()
        for item in os.listdir(temp_dir):
            if item.endswith(".mp3") and item.startswith("tmp"):
                try: os.remove(os.path.join(temp_dir, item))
                except OSError: pass
    except Exception as e: print(f"Error during temp file cleanup: {e}")

    app = create_gradio_app()
    print("Launching Gradio App...")
    try: app.launch(server_name="127.0.0.1", server_port=7860)
    except Exception as e:
        print(f"ERROR launching Gradio on 7860: {e}. Trying 7861...")
        try: app.launch(server_name="127.0.0.1", server_port=7861)
        except Exception as e2: print(f"ERROR launching Gradio on 7861 too: {e2}"); input("Press Enter...")