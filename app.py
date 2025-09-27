import gradio as gr
import gradio as gr
from shap_e_wrapper import generate_3d_mesh
import torch
from diffusers import StableDiffusionPipeline
try:
    from diffusers import StableZero123Pipeline
    zero123_available = True
except ImportError:
    zero123_available = False
from PIL import Image
import tempfile


# Load classic Stable Diffusion v1-4 pipeline (text-to-image) for Zero123 compatibility
sd_pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
sd_pipe = sd_pipe.to("cuda" if torch.cuda.is_available() else "cpu")

if zero123_available:
    zero123_pipe = StableZero123Pipeline.from_pretrained(
        "stabilityai/stable-zero123",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    zero123_pipe = zero123_pipe.to("cuda" if torch.cuda.is_available() else "cpu")

def text_to_3d(prompt):
    return generate_3d_mesh(prompt)

def zero123_pipeline(prompt):
    # 1. Generate image from text using SDXL with explicit arguments
    image = sd_pipe(
        prompt=prompt,
        negative_prompt=None,
        num_inference_steps=30
    ).images[0]
    # 2. Generate multi-view images from input image
    if not zero123_available:
        raise RuntimeError("StableZero123Pipeline is not available in your diffusers version.")
    output = zero123_pipe(image)
    # Save the first generated view as a PNG for display (or return all views as needed)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        output.images[0].save(tmp.name)
        img_path = tmp.name
    return img_path

def inference(prompt, model_name):
    print(f"[inference] prompt: {prompt}, model_name: {model_name}")
    if model_name == "Shap-E":
        result = generate_3d_mesh(prompt)
        print(f"[inference] Shap-E result: {result}")
        return result
    elif model_name == "Stable Zero123":
        result = zero123_pipeline(prompt)
        print(f"[inference] Zero123 result: {result}")
        return result
    else:
        raise ValueError(f"Unknown model selected: {model_name}")

with gr.Blocks() as demo:
    gr.Markdown("# Text-to-3D Generation Demo (Shap-E & Stable Zero123)")
    with gr.Row():
        model_selector = gr.Dropdown([
            "Shap-E",
            "Stable Zero123"
        ], value="Shap-E", label="Select Model")
    prompt_box = gr.Textbox(label="Enter your prompt")
    run_btn = gr.Button("Generate 3D Model")
    output_3d = gr.Model3D(label="3D Output (.obj or placeholder)")

    def run_inference(prompt, model_name):
        print(f"[run_inference] prompt: {prompt}, model_name: {model_name}")
        result = inference(prompt, model_name)
        print(f"[run_inference] output: {result}")
        if model_name == "Stable Zero123":
            # Zero123 does not generate 3D, so show a placeholder .obj or message
            # Here, we return None or a static .obj file if you want a visual placeholder
            return None
        else:
            return result

    run_btn.click(run_inference, inputs=[prompt_box, model_selector], outputs=output_3d)

if __name__ == "__main__":
    demo.launch()
