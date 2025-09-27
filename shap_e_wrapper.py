import torch
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model
from shap_e.util.notebooks import decode_latent_mesh
import tempfile
import os

def generate_3d_mesh(prompt: str, device: str = None) -> str:
    """
    Generates a 3D mesh from a text prompt using OpenAI Shap-E and saves it as an .obj file.
    Returns the path to the .obj file.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    # Load models
    from shap_e.models.download import load_config
    xm = load_model("transmitter", device)
    model = load_model("text300M", device)
    diffusion_config = load_config("diffusion")
    diffusion = diffusion_from_config(diffusion_config)

    # Sample latent
    latents = sample_latents(
        batch_size=1,
        model=model,
        diffusion=diffusion,
        model_kwargs=dict(texts=[prompt]),
        guidance_scale=15.0,
        clip_denoised=True,
        use_fp16=(device=="cuda"),
        use_karras=True,
        karras_steps=64,
        sigma_min=1e-3,
        sigma_max=160,
        s_churn=0,
        device=device,
        progress=True,
    )

    # Decode mesh
    mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()

    # Save mesh to a temporary .obj file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".obj") as tmp:
        obj_path = tmp.name
    with open(obj_path, "w") as f:
        mesh.write_obj(f)
    return obj_path
