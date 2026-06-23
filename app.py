import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
import segmentation_models_pytorch as smp
from PIL import Image
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
DEVICE = 'cpu' # Use CPU for inference to avoid CUDA errors on simple web apps
MODEL_PATH = 'best_multitask_spatial_model.pth' # Ensure this matches your saved file
CLASSES = ['background', 'liver', 'tumor']

# Page Config
st.set_page_config(page_title="LiTS Tumor Segmentor", page_icon="🏥", layout="wide")

# --- 2. MODEL DEFINITION (Must match training exactly) ---
class MultiTaskSpatialUNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Shared Encoder
        self.base_model = smp.Unet(
            encoder_name='timm-efficientnet-b0',
            encoder_weights=None, # No need to download weights, we load ours
            in_channels=5, 
            classes=3, 
            activation='softmax2d'
        )
        
        self.encoder = self.base_model.encoder
        self.seg_decoder = self.base_model.decoder
        self.seg_head = self.base_model.segmentation_head
        
        # Reconstruction Decoder
        self.recon_decoder = smp.decoders.unet.decoder.UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=(256, 128, 64, 32, 16),
            n_blocks=5,
            use_norm=True,
            add_center_block=True,
            attention_type=None
        )
        
        self.recon_head = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Tanh() 
        )

    def forward(self, x):
        features = self.encoder(x)
        
        # Handle decoder input format robustly
        try:
            seg_out = self.seg_decoder(*features)
        except TypeError:
            seg_out = self.seg_decoder(features)
            
        seg_mask = self.seg_head(seg_out)
        return seg_mask

# --- 3. HELPER FUNCTIONS ---

@st.cache_resource # Caches the model so it doesn't reload on every click
def load_model():
    model = MultiTaskSpatialUNet()
    try:
        # map_location='cpu' ensures it loads even if trained on GPU
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        return model
    except FileNotFoundError:
        st.error(f"Model file '{MODEL_PATH}' not found. Please upload it to the directory.")
        return None

def preprocess_image(image_pil):
    """
    Resizes, Normalizes, and Injects Spatial Features (CoordinateConv).
    """
    # 1. Convert to RGB and Resize
    img = np.array(image_pil.convert('RGB'))
    img = cv2.resize(img, (256, 256))
    
    # 2. Normalize (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_norm = img.astype(float) / 255.0
    img_norm = (img_norm - mean) / std
    
    # 3. Inject Spatial Features (X and Y gradients)
    h, w = 256, 256
    x_range = np.linspace(-1, 1, w)
    y_range = np.linspace(-1, 1, h)
    xv, yv = np.meshgrid(x_range, y_range)
    spatial_maps = np.stack([xv, yv], axis=-1).astype(np.float32)
    
    # Concatenate -> (256, 256, 5)
    img_spatial = np.concatenate([img_norm, spatial_maps], axis=-1)
    
    # To Tensor -> (1, 5, 256, 256)
    img_tensor = torch.from_numpy(img_spatial).permute(2, 0, 1).float().unsqueeze(0)
    return img, img_tensor

def create_overlay(original_image, pred_mask):
    """
    Creates a visual overlay of the segmentation on the original image.
    Liver = Red, Tumor = Green.
    """
    # pred_mask is (256, 256) with values 0, 1, 2
    overlay = np.zeros_like(original_image)
    
    # Colors: [R, G, B]
    # Class 1 (Liver) -> Red
    overlay[pred_mask == 1] = [255, 0, 0] 
    # Class 2 (Tumor) -> Green
    overlay[pred_mask == 2] = [0, 255, 0]
    
    # 1. Create a fully blended image of the whole slice
    # This avoids the "flattened array" error by keeping valid image shapes
    blended_full = cv2.addWeighted(original_image, 0.7, overlay, 0.3, 0)
    
    # 2. Create the final output: Start with the original image
    final_output = original_image.copy()
    
    # 3. Only replace pixels where the model predicted something (Liver or Tumor)
    mask_indices = (pred_mask > 0)
    final_output[mask_indices] = blended_full[mask_indices]
    
    return final_output

# --- 4. MAIN APP UI ---

st.title("🧠 Spatial AI: Liver Tumor Diagnostics")
st.markdown("""
This tool uses a **Spatial Multi-Task U-Net** to segment liver tumors from CT scans.
It explicitly models anatomical location using **CoordinateConv** layers.
""")

col1, col2 = st.columns([1, 2])

with col1:
    st.info("Upload a CT slice (JPG/PNG/TIFF)")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg", "tiff"])

if uploaded_file is not None:
    # Load and Preprocess
    image = Image.open(uploaded_file)
    original_img_np, input_tensor = preprocess_image(image)
    
    # Run Inference
    model = load_model()
    if model:
        with torch.no_grad():
            output = model(input_tensor.to(DEVICE))
            # Get class indices (0, 1, 2)
            pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
        
        # Generate Visualization
        overlay_img = create_overlay(original_img_np, pred_mask)
        
        # --- Display Results ---
        with col2:
            st.subheader("Diagnostic Results")
            
            tab1, tab2 = st.tabs(["Overlay View", "Side-by-Side"])
            
            with tab1:
                st.image(overlay_img, caption="AI Segmentation Overlay", use_container_width=True)
                
                # Legend
                st.markdown("""
                <div style="display: flex; gap: 20px;">
                    <span style="color:red; font-weight:bold;">■ Liver</span>
                    <span style="color:green; font-weight:bold;">■ Tumor</span>
                </div>
                """, unsafe_allow_html=True)
                
            with tab2:
                c1, c2 = st.columns(2)
                c1.image(original_img_np, caption="Original CT Slice", use_container_width=True)
                c2.image(overlay_img, caption="AI Prediction", use_container_width=True)
                
        # Metrics / Info (Optional)
        tumor_area = np.sum(pred_mask == 2)
        if tumor_area > 0:
            st.warning(f"⚠️ Tumor detected! (Approx area: {tumor_area} pixels)")
        else:
            st.success("✅ No tumor detected in this slice.")
