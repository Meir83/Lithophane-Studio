import streamlit as st
import numpy as np
import tempfile
import os
from lithophane import image_to_lithophane

@st.cache_data(show_spinner=False)
def get_fast_bg_removal(img_arr):
    import cv2
    import numpy as np
    from PIL import Image
    
    # Simple, fast GrabCut or Threshold-based background removal using OpenCV instead of heavy AI
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find the largest contour assuming the subject is the biggest object
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Create an empty mask
        mask = np.zeros_like(gray)
        # Find biggest contour
        c = max(contours, key=cv2.contourArea)
        # Draw finding on mask
        cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
        
        # Apply mask
        result = np.full_like(img_arr, 255) # White background
        result[mask == 255] = img_arr[mask == 255]
        return result
    return img_arr

st.set_page_config(page_title="Lithophane Studio", layout="wide", page_icon="🌙")

# Inject Modern/Premium CSS
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #292938 0%, #171720 100%);
        color: #e2e2e8;
    }
    .stButton>button {
        background: linear-gradient(135deg, #a855f7, #6366f1);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        transition: all 0.3s ease;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(168, 85, 247, 0.6);
        color: white;
    }
    .stDownloadButton>button {
        background: linear-gradient(135deg, #10b981, #059669);
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.4);
    }
    .stDownloadButton>button:hover {
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.6);
    }
    .title-gradient {
        background: -webkit-linear-gradient(45deg, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        font-size: 3rem;
        margin-bottom: 0rem;
        padding-bottom: 0.5rem;
    }
    .subtitle {
        color: #a1a1aa;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="title-gradient">Lithophane Studio</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Transform your precious memories into stunning 3D-printable art pieces.</p>', unsafe_allow_html=True)

# Sidebar Controls
st.sidebar.header("Settings")

# Image Pre-Processing Tools
st.sidebar.subheader("Preprocessing")
remove_bg = st.sidebar.checkbox("Isolate Subject / Remove BG", value=False, help="Fast algorithmic background removal (No AI). Works best on solid or high-contrast backgrounds.")
enable_cropping = st.sidebar.checkbox("Crop Image", value=False, help="Draw a box around your subject and crop out the rest.")

# Dimensions
st.sidebar.subheader("Dimensions")
width_mm = st.sidebar.number_input("Target Width (mm)", min_value=10.0, max_value=300.0, value=100.0, step=1.0)
resolution = st.sidebar.slider("Resolution (pixels/mm)", min_value=1.0, max_value=10.0, value=4.0, step=0.5, help="Higher resolution = more detail but larger file size.")

# Thickness
st.sidebar.subheader("Thickness (Light Handling)")
min_thickness = st.sidebar.number_input("Min Thickness (mm)", min_value=0.1, max_value=5.0, value=0.6, step=0.1, help="Thinnest part (brightest pixels).")
max_thickness = st.sidebar.number_input("Max Thickness (mm)", min_value=0.1, max_value=10.0, value=3.0, step=0.1, help="Thickest part (darkest pixels).")

# Frame
st.sidebar.subheader("Frame")
border_width = st.sidebar.number_input("Border Width (mm)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)

# Shape Settings
st.sidebar.subheader("Shape")
shape = st.sidebar.selectbox("Model Shape", ["Flat", "Curve", "Cylinder", "Sphere", "Circle", "Heart", "Hexagon"])

curve_angle = 180
if shape == "Curve":
    curve_angle = st.sidebar.slider("Curve Angle (degrees)", 10, 360, 120, 10, help="Angle of the arc. 180 is a half-circle.")
elif shape == "Cylinder":
    curve_angle = 360
    st.sidebar.caption("Cylinder wraps 360 degrees.")
elif shape == "Sphere":
    st.sidebar.caption("Sphere creates a full 360x180 degree ball/moon lamp.")

st.sidebar.subheader("Mounting Options")
add_hook = st.sidebar.checkbox("Add Wall Hook", value=False, help="Adds a ring at the top for hanging.")
add_stand = st.sidebar.checkbox("Add Stand Base", value=False, help="Adds a base at the bottom for standing on a table (Flat/Shaped only).")

# Image Adjustments
st.sidebar.subheader("Image Adjustments")
contrast = st.sidebar.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
brightness = st.sidebar.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
text_boost = st.sidebar.slider("Text Boost (Darken Text)", 1.0, 3.0, 1.0, 0.1, help="Makes dark areas (text) even darker/thicker to stand out.")

st.sidebar.subheader("Art Style (Filters)")
art_style = st.sidebar.selectbox("Processing Style", [
    "Standard (Continuous Depth)",
    "Posterized (Layered Colors)",
    "Line Art (Pencil Sketch)",
    "Halftone (Comic Dots)",
    "Stencil (High Contrast 2-Color)",
    "Dithered (Retro 1-Bit Pixel)"
])

gray_levels = 0
style_param = 1.0

if art_style == "Posterized (Layered Colors)":
    gray_levels = st.sidebar.number_input("Color Layers", min_value=2, max_value=255, value=4, step=1, help="Quantize the image into discrete thicknesses/colors.")
elif art_style == "Line Art (Pencil Sketch)":
    style_param = st.sidebar.slider("Stroke Thickness", min_value=1, max_value=50, value=21, step=2, help="Higher values create thicker, darker strokes.")
elif art_style == "Halftone (Comic Dots)":
    style_param = st.sidebar.slider("Dot Size Scale", min_value=1.0, max_value=10.0, value=2.0, step=0.5, help="Increase to make the halftone dots larger and more visible.")
elif art_style == "Stencil (High Contrast 2-Color)":
    style_param = st.sidebar.slider("Darkness Threshold", min_value=10, max_value=245, value=128, step=1, help="Adjust to capture more or fewer dark areas.")
elif art_style == "Dithered (Retro 1-Bit Pixel)":
    style_param = st.sidebar.slider("Pixel Chunkiness", min_value=1, max_value=8, value=1, step=1, help="Increase to make the visual pixels larger (lowers resolution before dithering).")

invert = st.sidebar.checkbox("Invert Colors (Negative)", value=False, help="Invert standard lithophane mapping (Dark=Thin).")
mirror = st.sidebar.checkbox("Flip Image (Fix Text/Hebrew)", value=False, help="Check this if your text appears backwards in the preview or print. Essential for Hebrew/Arabic.")

# Main Area
uploaded_file = st.file_uploader("Upload an Image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded_file is not None:
    from PIL import Image, ImageOps, ImageEnhance, ImageDraw
    import io
    
    # Initialize session state for pre-processing stages to prevent excessive loading
    if "original_image" not in st.session_state or st.session_state.get("last_uploaded") != uploaded_file.name:
        st.session_state.original_image = Image.open(uploaded_file)
        st.session_state.last_uploaded = uploaded_file.name
        
    image = st.session_state.original_image.copy()
    
    if remove_bg:
        with st.spinner("Isolating subject from background... (Fast)"):
            import numpy as np
            from PIL import Image
            img_arr = np.array(image.convert("RGB"))
            out_arr = get_fast_bg_removal(img_arr)
            image = Image.fromarray(out_arr)

    if enable_cropping:
        st.subheader("Image Cropping")
        from streamlit_cropper import st_cropper
        st.write("Draw a cropping box over your image below:")
        image = st_cropper(image, realtime_update=True, box_color='#a855f7', aspect_ratio=None)
        st.markdown("---")

    # Display Preview
    st.subheader("Final Processed Preview")
    
    # Create a mask overlay for preview if shape is Circle/Heart?
    # That would be cool but keep it simple first.
    
    # Apply rudimentary preview of settings
    if mirror:
        image = ImageOps.mirror(image)
    
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness)
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast)
    
    if art_style == "Line Art (Pencil Sketch)":
        import cv2
        import numpy as np
        img_arr = np.array(image.convert('RGB'))
        gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
        inv = cv2.bitwise_not(gray)
        # style_param controls kernel size. Must be odd.
        k = int(style_param)
        if k % 2 == 0: k += 1
        blur = cv2.GaussianBlur(inv, (k, k), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        image = Image.fromarray(sketch).convert('RGB')
    
    elif art_style == "Posterized (Layered Colors)":
        image = image.convert('L')
        import PIL.ImageOps
        if gray_levels == 2:
            image = image.point(lambda p: 255 if p > 128 else 0, '1').convert('RGB')
        else:
            image = PIL.ImageOps.posterize(image, max(1, int(8 - np.log2(gray_levels))))
            image = image.convert('RGB')
            
    elif art_style == "Stencil (High Contrast 2-Color)":
        threshold_val = int(style_param)
        image = image.convert('L').point(lambda p: 255 if p > threshold_val else 0, '1').convert('RGB')
        
    elif art_style == "Dithered (Retro 1-Bit Pixel)":
        # Simulate retro pixel styling
        chunk = int(style_param)
        if chunk > 1:
            w, h = image.size
            image = image.resize((w // chunk, h // chunk), Image.Resampling.LANCZOS)
            image = image.convert('1').convert('RGB')
            image = image.resize((w, h), Image.Resampling.NEAREST)
        else:
            image = image.convert('1').convert('RGB')
        
    elif art_style == "Halftone (Comic Dots)":
        # Detailed UI preview implementation for halftone dots to match backend logic
        import cv2
        import numpy as np
        img_arr = np.array(image.convert('L'))
        scale = float(style_param)
        if scale > 1.0:
            h, w = img_arr.shape
            img_arr = cv2.resize(img_arr, (int(w/scale), int(h/scale)), interpolation=cv2.INTER_AREA)

        bayer_matrix = np.array([
            [  0, 128,  32, 160],
            [192,  64, 224,  96],
            [ 48, 176,  16, 144],
            [240, 112, 208,  80]
        ])
        h_s, w_s = img_arr.shape
        tiled = np.tile(bayer_matrix, (h_s//4 + 1, w_s//4 + 1))[:h_s, :w_s]
        img_arr = np.where(img_arr > tiled, 255, 0).astype(np.uint8)
        
        if scale > 1.0:
            # Scale back up using NEAREST to preserve dot blocks
            img_arr = cv2.resize(img_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            
        image = Image.fromarray(img_arr).convert('RGB')

    if invert:
        image = ImageOps.invert(image.convert('RGB'))
    
    st.image(image, caption="Processed Preview (Approximation)", use_container_width=True)
    
    if mirror:
        st.info("ℹ️ Image processed with **Horizontal Flip**. Text should read correctly in this preview if it was backwards before.")
    else:
        st.caption("ℹ️ If your image has text (e.g. Hebrew), ensure it is readable in the preview above. If not, use the **Flip Image** checkbox in the sidebar.")

    st.markdown("---")
    
    # Output Filename Logic
    import os
    original_name = os.path.splitext(uploaded_file.name)[0]
    output_name = st.text_input("Output Filename (without extension)", value=original_name)
    
    # Initialize session state for generated files
    if "generated_models" not in st.session_state:
        st.session_state.generated_models = {}
    
    if st.button("Generate 3D Model", type="primary"):
        with st.spinner("Generating 3D Mesh... This may take a moment."):
            try:
                # We need to save our pre-processed image to a temp BytesIO to pass to the lithophane generator
                temp_img_io = io.BytesIO()
                image.save(temp_img_io, format='PNG')
                temp_img_io.seek(0)
                
                mesh = image_to_lithophane(
                    temp_img_io,
                    width_mm,
                    min_thickness,
                    max_thickness,
                    resolution,
                    border_width,
                    contrast,
                    brightness,
                    invert,
                    mirror,
                    shape,
                    curve_angle,
                    text_boost,
                    art_style,
                    gray_levels,
                    style_param,
                    add_hook,
                    add_stand
                )
                
                st.success("Lithophane Generated Successfully!")
                
                # Create temporary files for export and save to session state
                with tempfile.TemporaryDirectory() as tmpdirname:
                    stl_path = os.path.join(tmpdirname, f"{output_name}.stl")
                    obj_path = os.path.join(tmpdirname, f"{output_name}.obj")
                    
                    mesh.export(stl_path)
                    mesh.export(obj_path)
                    
                    with open(stl_path, "rb") as f:
                        stl_data = f.read()
                    with open(obj_path, "rb") as f:
                        obj_data = f.read()
                        
                # Store in session state so download buttons persist across reruns
                st.session_state.generated_models['stl'] = stl_data
                st.session_state.generated_models['obj'] = obj_data
                st.session_state.generated_models['name'] = output_name
                st.session_state.generated_models['details'] = f"Mesh Details: {mesh.vertices.shape[0]} vertices, {mesh.faces.shape[0]} faces."
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.exception(e)

    # Display download buttons OUTSIDE the button click scope!
    if "generated_models" in st.session_state and 'stl' in st.session_state.generated_models:
        st.download_button(
            label="Download STL",
            data=st.session_state.generated_models['stl'],
            file_name=f"{st.session_state.generated_models['name']}.stl",
            mime="model/stl"
        )
        st.download_button(
            label="Download OBJ",
            data=st.session_state.generated_models['obj'],
            file_name=f"{st.session_state.generated_models['name']}.obj",
            mime="model/obj"
        )
        st.info(st.session_state.generated_models['details'])
else:
    st.info("Please upload an image to start.")
