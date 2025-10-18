import cv2
import numpy as np
import os
from typing import List, Tuple, Dict, Any


# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --window-borderless --always-on-top --no-audio-playback

# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --always-on-top --no-audio-playback

# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --always-on-top --no-audio --no-audio-playback --window-width=360 --window-height=800 --window-borderless

# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --always-on-top --no-audio --no-audio-playback --window-width=180 --window-height=400 --window-borderless --window-x=1740 --window-y=680

# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --always-on-top --no-audio --no-audio-playback --window-width=360 --window-height=800 --window-borderless --window-x=1560 --window-y=280

# C:\Dev\scrcpy-win64-v3.3.3\scrcpy.exe -e -w --always-on-top --no-audio --no-audio-playback --window-width=360 --window-height=800 --window-borderless --window-x=0 --window-y=280

# Define the acceptable tolerance for color comparison (Euclidean distance in RGB space)
# A lower value means a stricter color match.
COLOR_TOLERANCE = 44 # Adjust this value based on how much variation is acceptable

def hex_to_bgr(hex_color: str) -> np.ndarray:
    """Converts a hexadecimal color string (e.g., 'FF1812') to an OpenCV BGR NumPy array."""
    hex_color = hex_color.lstrip('#')
    # Convert hex to BGR (OpenCV uses BGR channel order)
    b = int(hex_color[4:6], 16)
    g = int(hex_color[2:4], 16)
    r = int(hex_color[0:2], 16)
    return np.array([b, g, r], dtype=np.uint8)

def color_distance(color1: np.ndarray, color2: np.ndarray) -> float:
    """Calculates the Euclidean distance between two BGR color arrays."""
    # (B2-B1)^2 + (G2-G1)^2 + (R2-R1)^2
    return np.sqrt(np.sum((color1.astype(np.int32) - color2.astype(np.int32)) ** 2))

def find_pattern(
    image_path: str,
    rect_start_x: int,
    rect_start_y: int,
    rect_width: int,
    rect_height: int,
    pattern: List[Dict[str, Any]],
    output_message: str
) -> str:
    """
    Searches for a specific pixel pattern within a defined rectangle of an image.

    Args:
        image_path: Full path to the image file.
        rect_start_x: X-coordinate of the top-left corner of the search rectangle.
        rect_start_y: Y-coordinate of the top-left corner of the search rectangle.
        rect_width: Width of the search rectangle.
        rect_height: Height of the search rectangle.
        pattern: A list of dictionaries defining the pixels to check.
                 Each dict has: 'pos_x', 'pos_y' (relative to rect), 'color_hex'.
        output_message: The message to return if the pattern is found.

    Returns:
        The output_message if the pattern is matched, otherwise None.
    """
    if not os.path.exists(image_path):
        return f"Error: Image not found at {image_path}"

    try:
        # Load the image (OpenCV loads in BGR format)
        img = cv2.imread(image_path)
    except cv2.error as e:
        return f"Error loading image: {e}"
        
    if img is None:
        return f"Error: Could not read image at {image_path}. Check file format/corruption."

    img_h, img_w, _ = img.shape
    
    # 1. Define the search region and check bounds
    end_x = rect_start_x + rect_width
    end_y = rect_start_y + rect_height

    if end_x > img_w or end_y > img_h or rect_start_x < 0 or rect_start_y < 0:
        return f"Warning: Search rectangle ({rect_start_x},{rect_start_y} to {end_x},{end_y}) is outside image bounds ({img_w}x{img_h})."
        
    # Crop the search rectangle for cleaner access (optional, but good practice)
    search_rect = img[rect_start_y:end_y, rect_start_x:end_x]

    # 2. Check each pixel in the pattern
    for pixel in pattern:
        rel_x = pixel['pos_x']
        rel_y = pixel['pos_y']
        
        # Check if relative position is inside the search rectangle
        if not (0 <= rel_x < rect_width and 0 <= rel_y < rect_height):
            return f"Error: Relative position ({rel_x}, {rel_y}) is outside the defined search rectangle ({rect_width}x{rect_height})."
            
        # Get the actual color of the pixel from the search rectangle
        actual_color = search_rect[rel_y, rel_x] # Note: OpenCV indexing is [row, col] -> [y, x]
        
        # Convert the reference color from hex to BGR
        ref_color_bgr = hex_to_bgr(pixel['color_hex'])
        
        # Calculate the distance between the actual and reference colors
        dist = color_distance(actual_color, ref_color_bgr)
        
        # If the distance is greater than the tolerance, the pattern does NOT match
        if dist > COLOR_TOLERANCE:
            print(f"Mismatch: Pos ({rect_start_x + rel_x}, {rect_start_y + rel_y}). "
                  f"Expected near {pixel['color_hex']} (BGR: {ref_color_bgr}), "
                  f"Actual BGR: {actual_color}. Distance: {dist:.2f} (Tolerance: {COLOR_TOLERANCE}).")
            return None # Pattern not found

    # 3. If all pixels match the criteria, return the success message
    return output_message

# --- Configuration Section ---
# ⚠️ Ensure the 'screenshots' folder exists and 'ss.png' is inside it.

IMAGE_FOLDER = "screenshots"
IMAGE_FILENAME = "ss.png"
FULL_IMAGE_PATH = os.path.join(IMAGE_FOLDER, IMAGE_FILENAME)

# --- Example 01 Configuration ---
# Pixel 1: Pos 2, 4 - Color Black (using a dark gray/black reference '202020')
# Pixel 2: Pos 24, 6 - Color Black (using a dark gray/black reference '202020')
EXAMPLE_01_PATTERN = [
    {'pos_x': 8, 'pos_y': 5, 'color_hex': 'FF1812'},
    {'pos_x': 36, 'pos_y': 10, 'color_hex': 'FF1812'},
    {'pos_x': 32, 'pos_y': 6, 'color_hex': 'FFFFFF'},
]

# # --- Example 02 Configuration ---
# # Pixel 1: Pos 8, 5 - Color Red (using a bright red reference 'FF1812')
# # Pixel 2: Pos 31, 5 - Color White (using a white reference 'FFFFFF')
# # Pixel 3: Pos 36, 10 - Color Red (using a bright red reference 'FF1812')
# EXAMPLE_02_PATTERN = [
#     {'pos_x': 8, 'pos_y': 5, 'color_hex': 'FF1812'},
#     {'pos_x': 31, 'pos_y': 5, 'color_hex': 'FFFFFF'},
#     {'pos_x': 36, 'pos_y': 10, 'color_hex': 'FF1812'},
# ]

# --- Run the Examples ---
print(f"--- Searching in: {FULL_IMAGE_PATH} ---")

# Run Example 01 Search
print("\n--- Running Example 01: Looking for 'EMPTY' pattern ---")
result_01 = find_pattern(
    image_path=FULL_IMAGE_PATH,
    rect_start_x=1,
    rect_start_y=1,
    rect_width=48,
    rect_height=72,
    pattern=EXAMPLE_01_PATTERN,
    output_message="2d"
)
print(f"Result 01: {result_01}")

# print("\n-------------------------")

# # Run Example 02 Search
# print("\n--- Running Example 02: Looking for 'Ad' pattern ---")
# result_02 = find_pattern(
#     image_path=FULL_IMAGE_PATH,
#     rect_start_x=152,
#     rect_start_y=1,
#     rect_width=48,
#     rect_height=72,
#     pattern=EXAMPLE_02_PATTERN,
#     output_message="Ad"
# )
# print(f"Result 02: {result_02}")