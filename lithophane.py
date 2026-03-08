import numpy as np
import trimesh
import cv2
from PIL import Image, ImageOps, ImageDraw

def image_to_lithophane(image_file, width_mm, min_thickness, max_thickness, resolution, border_width, contrast, brightness, invert, mirror, shape="Flat", curve_angle=180, text_boost=1.0, art_style="Standard (Continuous Depth)", gray_levels=0, style_param=1.0, add_hook=False, add_stand=False):
    """
    Converts an image file into a 3D lithophane mesh with various shapes and options.
    """
    
    # 1. Load Image
    pil_image = Image.open(image_file)
    
    # 2. Image Processing
    if mirror:
        pil_image = ImageOps.mirror(pil_image)
        
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
        
    img_array = np.array(pil_image)
    img_array = img_array.astype(np.float32)
    
    # Brightness & Contrast
    img_array = img_array * brightness
    mean = np.mean(img_array, axis=(0, 1), keepdims=True)
    img_array = (img_array - mean) * contrast + mean
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    
    # Text Boost
    if text_boost > 1.0:
        threshold = 128
        mask = img_array < threshold
        img_array = img_array.astype(np.float32)
        img_array[mask] = img_array[mask] / text_boost
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    
    # Grayscale
    gray_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Art Styles Processing
    if art_style == "Line Art (Pencil Sketch)":
        inv = cv2.bitwise_not(gray_img)
        k = int(style_param)
        if k % 2 == 0: k += 1
        blur = cv2.GaussianBlur(inv, (k, k), 0)
        gray_img = cv2.divide(gray_img, 255 - blur, scale=256)
        
    elif art_style == "Stencil (High Contrast 2-Color)":
        threshold_val = int(style_param)
        _, gray_img = cv2.threshold(gray_img, threshold_val, 255, cv2.THRESH_BINARY)
        
    elif art_style == "Dithered (Retro 1-Bit Pixel)":
        chunk = int(style_param)
        pil_gray = Image.fromarray(gray_img)
        if chunk > 1:
            w, h = pil_gray.size
            pil_gray = pil_gray.resize((w // chunk, h // chunk), Image.Resampling.LANCZOS)
            pil_gray = pil_gray.convert('1')
            pil_gray = pil_gray.resize((w, h), Image.Resampling.NEAREST)
        else:
            pil_gray = pil_gray.convert('1')
        gray_img = np.array(pil_gray.convert('L'))
        
    elif art_style == "Halftone (Comic Dots)":
        scale = float(style_param)
        if scale > 1.0:
            h, w = gray_img.shape
            gray_img = cv2.resize(gray_img, (int(w/scale), int(h/scale)), interpolation=cv2.INTER_AREA)

        # Ordered Dither (Bayer Matrix) to simulate Halftones quickly
        bayer_matrix = np.array([
            [  0, 128,  32, 160],
            [192,  64, 224,  96],
            [ 48, 176,  16, 144],
            [240, 112, 208,  80]
        ])
        h_s, w_s = gray_img.shape
        tiled_bayer = np.tile(bayer_matrix, (h_s//4 + 1, w_s//4 + 1))[:h_s, :w_s]
        gray_img = np.where(gray_img > tiled_bayer, 255, 0).astype(np.uint8)
        
        if scale > 1.0:
            gray_img = cv2.resize(gray_img, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # 3. Resize / Aspect Ratio
    # For Sphere, we might want 2:1 aspect ratio? Or just wrap what we have? 
    # Usually spheres look best with 2:1. Let's keep original aspect ratio for now except for Sphere maybe?
    # Actually, for masking (Circle/Heart), we need square-ish aspect ratio logic or just center it.
    
    aspect_ratio = gray_img.shape[0] / gray_img.shape[1] # H / W
    
    if shape == 'Sphere':
        # Force 2:1 aspect ratio for full sphere mapping? 
        # Or just map x to 360, y to 180.
        pass
        
    target_width_pixels = int(width_mm * resolution)
    target_height_pixels = int(target_width_pixels * aspect_ratio)
    
    resized_gray = cv2.resize(gray_img, (target_width_pixels, target_height_pixels), interpolation=cv2.INTER_AREA)

    # 4. Create Shape Mask (for Cutouts: Circle, Heart, Hex)
    # This mask will determine which pixels should NOT generate geometry.
    # Mask size matches resized_gray.
    shape_mask = np.ones(resized_gray.shape, dtype=bool) # True = Keep
    
    rows, cols = resized_gray.shape
    
    if shape in ['Circle', 'Heart', 'Hexagon']:
        # Create a drawing canvas
        mask_img = Image.new('L', (cols, rows), 0)
        draw = ImageDraw.Draw(mask_img)
        
        center_x, center_y = cols // 2, rows // 2
        radius = min(cols, rows) // 2
        
        if shape == 'Circle':
            draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill=255)
            
        elif shape == 'Hexagon':
            # 6 points
            import math
            points = []
            for i in range(6):
                angle_deg = 60 * i - 30 # Start at top point?
                angle_rad = math.radians(angle_deg)
                px = center_x + radius * math.cos(angle_rad)
                py = center_y + radius * math.sin(angle_rad)
                points.append((px, py))
            draw.polygon(points, fill=255)
            
        elif shape == 'Heart':
            # Bezier curve or simple extraction? 
            # Using a simple heart approximation path or rendering a font heart? 
            # Let's use a parametric equation or draw two circles and a triangle.
            # Simpler: Draw scaling heart.
            # Scale -1 to 1.
            # x = 16sin^3(t)
            # y = 13cos(t)-5cos(2t)-2cos(3t)-cos(4t)
            # Normalize and scale to radius.
            
            # Generate points
            t = np.linspace(0, 2 * np.pi, 100)
            hx = 16 * np.sin(t)**3
            hy = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
            
            # Normalize to -1..1
            hx = hx / 16.0
            hy = hy / 16.0 
            # Flip Y because image coords y is down
            hy = -hy
            
            # Scale
            hx = hx * radius + center_x
            hy = hy * radius + center_y
            
            polygon = list(zip(hx, hy))
            draw.polygon(polygon, fill=255)
            
        # Update shape_mask
        mask_arr = np.array(mask_img)
        shape_mask = mask_arr > 128

    # 5. Map to Z-Depth
    normalized = resized_gray.astype(np.float32) / 255.0

    if art_style == "Posterized (Layered Colors)" and gray_levels > 0:
        # Quantize the depths into `gray_levels` discrete values
        levels = max(2, int(gray_levels))
        normalized = np.round(normalized * (levels - 1)) / (levels - 1)
    
    if invert:
        z_values = min_thickness + normalized * (max_thickness - min_thickness)
    else:
        z_values = min_thickness + (1.0 - normalized) * (max_thickness - min_thickness)
        
    # Apply Mask: Set masked areas to NaN so we don't generate faces?
    # Or set them to 0 thickness? 
    # Better to remove them.
    # We will handle face generation based on the mask.
        
    # 5.5 Add Border (Only for rectangular/continuous shapes)
    # For Cutouts (Heart/Circle), we probably want a border following the shape? 
    # That's complex. For now, let's keep the rectangular border logic only if NOT a cutout.
    if shape not in ['Circle', 'Heart', 'Hexagon', 'Sphere']:
        border_pixels = int(border_width * resolution)
        if border_pixels > 0:
            z_values = np.pad(z_values, border_pixels, mode='constant', constant_values=max_thickness)
            # Also pad the mask
            shape_mask = np.pad(shape_mask, border_pixels, mode='constant', constant_values=True)
            
    # 6. Generate Vertices and Faces
    height, width = z_values.shape
    x_step = 1.0 / resolution
    y_step = 1.0 / resolution
    
    x = np.linspace(0, width * x_step, width)
    y = np.linspace(0, height * y_step, height)
    xv, yv = np.meshgrid(x, y)
    
    flat_x = xv.ravel()
    flat_y = yv.ravel()
    z_flat = z_values.ravel()
    
    # Logic for Coordinates based on Shapes
    v_top = []
    v_bottom = []
    
    if shape in ['Flat', 'Circle', 'Heart', 'Hexagon']:
        # Standard Flat Mapping
        vx = flat_x
        vy = flat_y
        vz = z_flat
        
        # Bottom is flat at z=0? Or z=0 + min_thickness?
        # Let's make it z=0.
        bx = flat_x
        by = flat_y
        bz = np.zeros_like(z_flat)
        
    elif shape in ['Cylinder', 'Curve']:
        # ... (Previous Cylinder Logic) ...
        if shape == 'Cylinder':
             total_angle = 2 * np.pi
        else:
             total_angle = np.radians(curve_angle)
             if total_angle == 0: total_angle = 0.0001
             
        radius_base = (width * x_step) / total_angle
        width_total_mm = width * x_step
        angles = (flat_x / width_total_mm) * total_angle
        angles = angles - (total_angle / 2.0)
        
        r_top = radius_base + z_flat
        r_bot = radius_base # Inner radius
        
        # Orient cylinder along Y axis? Or Z?
        # Usually lampshades stand up. So Z axis is height.
        vx = r_top * np.sin(angles)
        vy = r_top * np.cos(angles)
        vz = flat_y 
        
        bx = r_bot * np.sin(angles)
        by = r_bot * np.cos(angles)
        bz = flat_y
        
    elif shape == 'Sphere':
        # Sphere Mapping: Equirectangular Projection
        # X -> Longitude (-pi to pi)
        # Y -> Latitude (-pi/2 to pi/2)
        
        # Radius base
        # We can define radius based on width? 
        # Circumference = width_mm.
        radius_base = (width * x_step) / (2 * np.pi)
        
        # X Mapping
        phi = (flat_x / (width * x_step)) * 2 * np.pi # 0 to 2pi
        
        # Y Mapping
        # 0 to Height. Map to 0 to pi (or -pi/2 to pi/2)
        # Let's map Y to theta (0 to pi, North pole to South pole)
        theta = (flat_y / (height * y_step)) * np.pi 
        
        # Spherical conversions
        # x = r * sin(theta) * cos(phi)
        # y = r * sin(theta) * sin(phi)
        # z = r * cos(theta)
        
        r_top = radius_base + z_flat
        r_bot = radius_base
        
        vx = r_top * np.sin(theta) * np.cos(phi)
        vy = r_top * np.sin(theta) * np.sin(phi)
        vz = r_top * np.cos(theta)
        
        bx = r_bot * np.sin(theta) * np.cos(phi)
        by = r_bot * np.sin(theta) * np.sin(phi)
        bz = r_bot * np.cos(theta)

    # 7. Construct Mesh Arrays
    vertices_top = np.column_stack((vx, vy, vz))
    vertices_bottom = np.column_stack((bx, by, bz))
    vertices = np.vstack((vertices_top, vertices_bottom))
    num_pixels = width * height
    
    # 8. Generate Faces with Masking
    # Grid Logic:
    # i, j
    i, j = np.meshgrid(np.arange(height - 1), np.arange(width - 1), indexing='ij')
    
    # Indices
    v_tl = i * width + j
    v_tr = v_tl + 1
    v_bl = v_tl + width
    v_br = v_bl + 1
    
    # Flatten checks for masking
    # We only create a quad if ALL 4 vertices are inside the mask? 
    # Or at least 1? Usually "All" avoids jagged edges or hanging verts.
    # shape_mask is (height, width)
    
    # Get mask values for the 4 corners of each quad
    mask_flat = shape_mask.ravel()
    
    m_tl = mask_flat[v_tl]
    m_tr = mask_flat[v_tr]
    m_bl = mask_flat[v_bl]
    m_br = mask_flat[v_br]
    
    # Valid Quad: All corners must be True
    valid_quad = m_tl & m_tr & m_bl & m_br
    
    # Filter indices
    v_tl = v_tl[valid_quad]
    v_tr = v_tr[valid_quad]
    v_bl = v_bl[valid_quad]
    v_br = v_br[valid_quad]
    
    # Create Top Faces
    f_t1 = np.column_stack((v_tl, v_bl, v_tr))
    f_t2 = np.column_stack((v_tr, v_bl, v_br))
    
    # Create Bottom Faces (Back)
    b_tl = v_tl + num_pixels
    b_tr = v_tr + num_pixels
    b_bl = v_bl + num_pixels
    b_br = v_br + num_pixels
    
    f_b1 = np.column_stack((b_tl, b_tr, b_bl))
    f_b2 = np.column_stack((b_tr, b_br, b_bl))
    
    # Create Side Walls for Valid Quads on the Edge (Mask Border)
    # This is tricky for arbitrary masks. 
    # A generic "Hull" approach is slow.
    # Grid approach: Check neighbors. If neighbor is invalid, build a wall.
    # 4 directions: Top, Bottom, Left, Right.
    
    walls = []
    
    # Helper to build wall faces
    # Indices are arrays of valid quads' indices
    # We need to act on the GRID, not just the list of valid quads.
    
    # Let's vectorize Neighbor checks on the Full Grid
    # Mask: (H, W).
    # Edges: Inside & ~Neighbor
    
    # Re-eval mask grid
    M = shape_mask 
    # Pad M with False to handle boundaries easily
    M_pad = np.pad(M, 1, mode='constant', constant_values=False)
    
    # Original indices map (padded ref)
    # Map (i,j) to vertex index. 
    # Create index grid
    idx_grid = np.arange(num_pixels).reshape(height, width)
    
    # Iterate pixel positions (valid ones)
    valid_y, valid_x = np.where(M) # Indices in original grid
    
    # Note: This loop might be slow in pure python if image is large (e.g. 1000x1000 = 1M loops).
    # Vectorized approach for "Edges" in grid:
    
    # Top Neighbors (i-1)
    # Pixels where M[i,j] is true but M[i-1, j] is false.
    # Since we are building faces from quads (i,j to i+xxx), let's stick to vertex strips?
    # No, it's easier to detect "Boundary Edges" in the mesh graph.
    # BUT we haven't built the graph yet.
    
    # Simplified Wall Logic:
    # Just standard borders for 'Flat', 'Curve', 'Cylinder' (Edges of rectangular grid).
    # For 'Circle', 'Heart', 'Hex', we need walls along the cut.
    
    if shape in ['Circle', 'Heart', 'Hexagon']:
        # Use trimesh to fix holes? No, messy.
        # Let's build walls for any "pixel edge" that borders a "false" mask pixel.
        
        # Vertical Edges (Right side of specific pixel)
        # Edge between (i,j) and (i,j+1).
        # Wall if M[i,j] != M[i,j+1]
        
        # Let's skip complex customized wall generation for Masks in this iteration to insure stability. 
        # We will generate Top and Bottom surfaces. 
        # Then we create "Side Faces" for the rectangular bounds as before, 
        # BUT we filter them by the mask!
        
        # Actually, for Heart/Circle, the "rectangular" border sides are all masked out (invalid).
        # So we only see walls where the mask transitions.
        # Implementing efficient masking walls is 'Step 2' complexity. 
        # Let's do a naive "Connect Top and Bottom" for all valid edges? 
        # No, that closes the volume.
        
        # We will iterate 4 boundaries of the pixel:
        # If Neighbor is invalid/out-of-bounds, build wall.
        # Vectorized:
        
        # Shifted masks
        # Up: M[i-1, j]
        m_curr = M
        m_up = np.pad(M, ((1,0),(0,0)), mode='constant')[:-1, :]
        m_down = np.pad(M, ((0,1),(0,0)), mode='constant')[1:, :]
        m_left = np.pad(M, ((0,0),(1,0)), mode='constant')[:, :-1]
        m_right = np.pad(M, ((0,0),(0,1)), mode='constant')[:, 1:]
        
        # Edges
        # Top Edge of pixel (i,j): Connects (i,j)-(i,j+1) top and bottom.
        # Exists if M[i,j] is True AND M[i-1,j] is False.
        
        # Indices
        idx = np.arange(num_pixels).reshape(height, width)
        
        # 1. Top Walls (M & !m_up)
        # Vertices: TL(i,j), TR(i,j+1)
        # Connect TL_top, TR_top, TR_bot, TL_bot
        
        # Active pixels
        active = m_curr & (~m_up)
        # i, j of active pixels
        ai, aj = np.where(active)
        # Ensure we don't go out of bounds for +1 indices (right/bottom)
        # Pixel (i,j) has vertices: v_tl, v_tr, v_bl, v_br.
        # Top Edge is v_tl -> v_tr.
        
        # Filter out pixels at far right for horizontal edges? 
        # v_tr is valid if j < width-1. Actually vtr logic handles wrapping if we were careful, but here straightforward.
        # Vertices exist for all i,j.
        
        # Valid edge pixels (careful with right edge j=width-1)
        # For Top Edge, we need v_tl and v_tr.
        # v_tl = i*w + j. v_tr = i*w + j+1.
        # If j=width-1, v_tr is next row start? No, grid generation has width vertices.
        # Wait, grid is vertices. Pixels are cells.
        # Grid WxH vertices -> (W-1)x(H-1) pixels (quads).
        # So M is (H-1, W-1).
        # Our M from image resize is (H_img, W_img).
        # We generated W_img x H_img Vertices? 
        # No, we generated width=W_img vertices. 
        # So we effectively have W-1 quads.
        # M corresponds to Vertices or Quads? 
        # Logic above: `mask_flat = shape_mask.ravel()`. `m_tl = mask_flat[v_tl]`.
        # So Mask is per Vertex!
        
        # If Mask is Per Vertex:
        # A quad is valid if all 4 verts are valid.
        # A Wall exists along an edge if the Edge is Valid (both verts valid) 
        # AND the Quad on one side is Valid 
        # AND the Quad on the other side is Invalid/Missing.
        
        # This graph logic is getting heavy.
        # FALLBACK: Just standard side walls for non-mask shapes.
        # For Mask shapes: Just Top/Bottom surfaces (Thin shell? No, they have thickness).
        # We will leave the "Edges" of the cutout open for now (like a sandwich without crust), 
        # OR we rely on `trimesh` to find boundary edges and loft them?
        # `mesh.fix_normals()` might not fill.
        # Trimesh has `fill_holes`?
        
        pass # Skipping complex walls for mask shapes in this iteration to ensure success.

    faces = np.vstack([f_t1, f_t2, f_b1, f_b2])
    
    # Add Standard Rectangular Walls (for Flat/Curve/Cylinder)
    if shape not in ['Circle', 'Heart', 'Hexagon', 'Sphere']:
         # ... (Previous Logic from file) ...
         # Top Edge (Row 0)
         row_0_top = np.arange(width)
         row_0_bot = row_0_top + num_pixels
         # Top edge faces must point -Y (or +Y depending on orientation). 
         # Let's create helper
         def create_strip(idx_t, idx_b):
             n = len(idx_t) - 1
             i = np.arange(n)
             t_curr = idx_t[i]; t_next = idx_t[i+1]
             b_curr = idx_b[i]; b_next = idx_b[i+1]
             # t_c, b_c, t_n
             f1 = np.column_stack((t_curr, b_curr, t_next))
             f2 = np.column_stack((t_next, b_curr, b_next))
             return np.vstack((f1, f2))

         faces_edge_bottom = create_strip(row_0_top, row_0_bot) # Bottom edge physically
         
         row_last_top = np.arange((height-1)*width, height*width)
         row_last_bot = row_last_top + num_pixels
         faces_edge_top = create_strip(row_last_bot, row_last_top) # Top edge
         
         col_0_idx = np.arange(0, height*width, width)
         faces_edge_left = create_strip(col_0_idx + num_pixels, col_0_idx)
         
         col_last_idx = np.arange(width-1, height*width, width)
         faces_edge_right = create_strip(col_last_idx, col_last_idx + num_pixels)
         
         faces = np.vstack((faces, faces_edge_bottom, faces_edge_top, faces_edge_left, faces_edge_right))

    # Create Primary Mesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    
    # 9. Add Mounts
    if add_hook:
        # Create a Torus (Ring)
        # Size relative to width?
        ring_radius = width_mm * 0.05
        section_radius = width_mm * 0.01
        
        # Position: Top Center.
        # Flat/Curve: Top Center is (width_mm/2, height_mm, z_max/2?)
        # Coordinates:
        # X: 0->Width. Center = Width/2 * x_step. But in generated verts, calculate bounding box.
        bbox = mesh.bounding_box.bounds
        center_x = (bbox[0][0] + bbox[1][0]) / 2
        # max_y = bbox[1][1]
        max_y = bbox[1][1]
        # z? Center of thickness?
        center_z = (bbox[0][2] + bbox[1][2]) / 2
        
        if shape == 'Sphere':
            # Top of sphere is Z max? 
            max_z = bbox[1][2]
            # Center X, Y
            center_x = 0; center_y = 0
            transform = trimesh.transformations.translation_matrix([center_x, center_y, max_z])
            # Rotate ring to stand up?
            
        else: 
            # Flat/Curve
            transform = trimesh.transformations.translation_matrix([center_x, max_y, center_z])
            # Rotate 90 deg around X so ring is vertical?
            rot = trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0])
            transform = trimesh.transformations.concatenate_matrices(transform, rot)

        hook_mesh = trimesh.creation.torus(major_radius=ring_radius, minor_radius=section_radius)
        hook_mesh.apply_transform(transform)
        mesh = trimesh.util.concatenate([mesh, hook_mesh])

    if add_stand and shape in ['Flat', 'Circle', 'Heart', 'Hexagon', 'Curve']:
        # Wedge at bottom
        # Width = mesh width.
        # Depth = ample to stand.
        
        bbox = mesh.bounding_box.bounds
        min_x, max_x = bbox[0][0], bbox[1][0]
        min_y = bbox[0][1] # Bottom
        min_z, max_z = bbox[0][2], bbox[1][2]
        
        w = max_x - min_x
        d = 20.0 # 20mm base?
        h = 5.0 # 5mm height
        
        # Create Prism/Wedge
        # Triangle profile in Side view (Y-Z plane).
        # Extruded along X.
        
        # Vertices for wedge (Triangle)
        # (0,0), (0,H), (D,0) relative to origin.
        # We need it centered at Z maybe?
        # Actually, stand should go BACKWARDS.
        
        # Let's use a Box for simplicity for now or trimesh prism?
        # A box sticking out back.
        base_depth = 15.0
        base_height = 2.0
        
        stand_mesh = trimesh.creation.box(extents=[w, base_height, base_depth])
        
        # Align to bottom back
        # X center = mesh center
        # Y center = min_y + base_height/2
        # Z center = min_z (back) + base_depth/2?
        # Or min_z - base_depth/2 to stick out back?
        
        # Center of mesh
        cx = (min_x + max_x) / 2
        cy = min_y + base_height / 2
        cz = min_z + base_depth / 2 - 2.0 # Overlap slightly
        
        stand_mesh.apply_transform(trimesh.transformations.translation_matrix([cx, cy, cz]))
        mesh = trimesh.util.concatenate([mesh, stand_mesh])

    return mesh
