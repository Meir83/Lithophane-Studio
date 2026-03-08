# Lithophane Studio 🗿

Transform your precious memories into stunning 3D-printable art pieces. 
This application is a local AI-powered web tool that converts 2D images into 3D printable meshes (STLs/OBJs).

## Features
- **Modern UI:** Premium dark-themed UI built on Streamlit.
- **Multiple Shapes:** Create Flat, Curved, Cylindrical, Spherical, Heart, or Hexagon-shaped lithophanes.
- **Processing Styles:**
  - Standard Continuous Depth
  - Posterized (Layered Colors for multi-color printing)
  - Line Art (Pencil Sketch wireframes)
  - Halftone (Comic Dots)
  - Stencil (High Contrast)
  - Dithered (Retro 1-Bit Pixel)
- **Pre-Processing:** Built-in tools for cropping and isolating the subject to remove backgrounds.
- **Adjustments:** Tweak brightness, contrast, size, thickness, and add hanging/standing mounts.

## How to Run
Run the included Windows batch file to start the web app:
`Start Lithophane Generator.bat`

*or run manually:*
`python manual_run.py`

## Requirements
To install backend requirements via pip:
`pip install streamlit numpy trimesh scipy Pillow opencv-python-headless streamlit-cropper`
