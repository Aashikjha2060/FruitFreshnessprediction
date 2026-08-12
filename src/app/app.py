import gradio as gr
from src.pipeline.prediction_pipeline import PredictionPipeline
import numpy as np
from PIL import Image

pipeline = PredictionPipeline()

def predict_single(image):
    
    if image is None:
        return None, "No image detected!", "No image detected!"
    img = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    result = pipeline.predict(img)
    annotated_img = pipeline.annotate(img, result)
    return annotated_img, result["category"], result["freshness"]

app_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --fresh-ink: #18352b;
    --fresh-muted: #60766c;
    --fresh-green: #2f7d5a;
    --fresh-green-dark: #205b40;
    --fresh-cream: #f7faf5;
    --fresh-line: #d9e6dc;
}

body {
    background: #edf4ed !important;
}

.gradio-container {
    max-width: 1080px !important;
    min-height: 100vh;
    padding: 42px 28px 56px !important;
    background: var(--fresh-cream);
    color: var(--fresh-ink);
    font-family: 'DM Sans', sans-serif !important;
}

h1 {
    margin: 0 0 28px !important;
    color: var(--fresh-ink) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: clamp(2rem, 4vw, 3.2rem) !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
}

.tabs {
    border: 1px solid var(--fresh-line) !important;
    border-radius: 18px !important;
    background: #ffffff !important;
    box-shadow: 0 18px 45px rgba(32, 91, 64, 0.08) !important;
    overflow: hidden;
}

.tab-nav {
    gap: 6px !important;
    padding: 8px 14px 0 !important;
    border-bottom: 1px solid var(--fresh-line) !important;
    background: #fbfdf9 !important;
}

.tab-nav button {
    padding: 14px 18px !important;
    border: 0 !important;
    color: var(--fresh-muted) !important;
    font-weight: 600 !important;
}

.tab-nav button.selected {
    color: var(--fresh-green-dark) !important;
    border-bottom: 3px solid var(--fresh-green) !important;
}

.tabitem {
    padding: 24px !important;
}

.image-container {
    min-height: 260px !important;
    border: 1.5px dashed #b7cfbd !important;
    border-radius: 14px !important;
    background: #f8fcf7 !important;
}

.image-container:hover {
    border-color: var(--fresh-green) !important;
    background: #f2faf3 !important;
}

label span, .block-label {
    color: var(--fresh-ink) !important;
    font-weight: 700 !important;
}

button.primary {
    min-height: 48px !important;
    border: 0 !important;
    border-radius: 10px !important;
    background: var(--fresh-green) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 18px rgba(47, 125, 90, 0.2) !important;
}

button.primary:hover {
    background: var(--fresh-green-dark) !important;
}

textarea, input {
    border-color: var(--fresh-line) !important;
    border-radius: 10px !important;
    background: #fbfdf9 !important;
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 26px 14px 36px !important;
    }

    .tabitem {
        padding: 16px !important;
    }
}
"""

with gr.Blocks(css=app_css) as demo:
    gr.Markdown("# Food Freshness Detection")

    with gr.Tab("Image Upload"):
        image = gr.Image(sources=["upload"], label="Upload an Image")
        out_img = gr.Image()
        cat = gr.Textbox(label="Category")
        fresh = gr.Textbox(label="Freshness")
        btn = gr.Button("Predict on Image")
        btn.click(predict_single, inputs=image, outputs=[out_img, cat, fresh])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
