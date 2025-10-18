import cv2
import numpy as np
import os
from typing import List, Tuple, Dict, Any, Optional

# Define the acceptable tolerance for color comparison (Euclidean distance in RGB space)
COLOR_TOLERANCE = 44
RED = "FF1812"
WHITE = "FFFFFF"
BLACK = "202020"
GRAY = "D2D2D2"
GREEN = "156E65"

def hex_to_bgr(hex_color: str) -> np.ndarray:
    """Converts a hexadecimal color string to an OpenCV BGR NumPy array."""
    hex_color = hex_color.lstrip('#')
    b = int(hex_color[4:6], 16)
    g = int(hex_color[2:4], 16)
    r = int(hex_color[0:2], 16)
    return np.array([b, g, r], dtype=np.uint8)

def color_distance(color1: np.ndarray, color2: np.ndarray) -> float:
    """Calculates the Euclidean distance between two BGR color arrays."""
    return np.sqrt(np.sum((color1.astype(np.int32) - color2.astype(np.int32)) ** 2))

def find_pattern_single(
    search_rect: np.ndarray,
    rect_start_x: int,
    rect_start_y: int,
    rect_width: int,
    rect_height: int,
    pattern: List[Dict[str, Any]],
) -> Optional[bool]:
    """
    Searches for a specific pixel pattern within a predefined search rectangle.
    
    Returns: True if pattern is matched, False if not, None on configuration error.
    """
    
    # 2. Check each pixel in the pattern
    for pixel in pattern:
        rel_x = pixel['pos_x']
        rel_y = pixel['pos_y']
        
        # Check if relative position is inside the search rectangle
        if not (0 <= rel_x < rect_width and 0 <= rel_y < rect_height):
            print(f"Error: Relative position ({rel_x}, {rel_y}) is outside the defined search rectangle ({rect_width}x{rect_height}).")
            return None # Configuration Error
            
        # Get the actual color of the pixel from the search rectangle
        # Note: OpenCV indexing is [row, col] -> [y, x]
        actual_color = search_rect[rel_y, rel_x] 
        
        # Convert the reference color from hex to BGR
        ref_color_bgr = hex_to_bgr(pixel['color_hex'])
        
        # Calculate the distance between the actual and reference colors
        dist = color_distance(actual_color, ref_color_bgr)
        
        # If the distance is greater than the tolerance, the pattern does NOT match
        if dist > COLOR_TOLERANCE:
            # Optionally print mismatch details for debugging
            # print(f"Mismatch: Absolute Pos ({rect_start_x + rel_x}, {rect_start_y + rel_y}). Distance: {dist:.2f}")
            return False # Pattern not found

    # If all pixels match the criteria
    return True 


def find_and_report_all_patterns(
    image_path: str,
    rect_start_x: int,
    rect_start_y: int,
    rect_width: int,
    rect_height: int,
    all_patterns: List[Dict[str, Any]]
) -> List[str]:
    """
    Loads the image, extracts the search rectangle, and checks it against ALL predefined patterns.

    Returns: A list of the output_messages for all matched patterns.
    """
    if not os.path.exists(image_path):
        return [f"Error: Image not found at {image_path}"]

    try:
        img = cv2.imread(image_path)
    except cv2.error as e:
        return [f"Error loading image: {e}"]
        
    if img is None:
        return [f"Error: Could not read image at {image_path}."]

    img_h, img_w, _ = img.shape
    
    end_x = rect_start_x + rect_width
    end_y = rect_start_y + rect_height

    if end_x > img_w or end_y > img_h or rect_start_x < 0 or rect_start_y < 0:
        return [f"Warning: Search rectangle is outside image bounds ({img_w}x{img_h})."]
        
    # 1. Extract the search rectangle once
    search_rect = img[rect_start_y:end_y, rect_start_x:end_x]
    
    matched_outputs = []

    # 2. Iterate through all predefined patterns
    for pattern_unit in all_patterns:
        output_value = pattern_unit['output_value']
        pattern = pattern_unit['pattern']
        
        match_result = find_pattern_single(
            search_rect=search_rect,
            rect_start_x=rect_start_x,
            rect_start_y=rect_start_y,
            rect_width=rect_width,
            rect_height=rect_height,
            pattern=pattern
        )
        
        if match_result is True:
            matched_outputs.append(output_value)
            
    return matched_outputs

# --------------------------------------------------------------------------------
## 🚀 Configuration Section: Define All Patterns 
# --------------------------------------------------------------------------------

EMPTY = [
  {'pos_x': 4, 'pos_y': 4, 'color_hex': GREEN},
]

CLUB = [
  {'pos_x': 34, 'pos_y': 5, 'color_hex': GRAY},
]

DIAMOND = [
  {'pos_x': 32, 'pos_y': 6, 'color_hex': WHITE},
  {'pos_x': 32, 'pos_y': 16, 'color_hex': WHITE},
  {'pos_x': 43, 'pos_y': 6, 'color_hex': WHITE},
  {'pos_x': 43, 'pos_y': 16, 'color_hex': WHITE},
  {'pos_x': 36, 'pos_y': 10, 'color_hex': RED},
]

SPADE = [
  {'pos_x': 34, 'pos_y': 6, 'color_hex': BLACK},
  {'pos_x': 39, 'pos_y': 6, 'color_hex': BLACK},
  {'pos_x': 33, 'pos_y': 7, 'color_hex': BLACK},
  {'pos_x': 40, 'pos_y': 7, 'color_hex': BLACK},
  {'pos_x': 33, 'pos_y': 5, 'color_hex': WHITE},
]

HEART = [
  {'pos_x': 32, 'pos_y': 6, 'color_hex': RED},
  {'pos_x': 43, 'pos_y': 6, 'color_hex': RED},
  {'pos_x': 36, 'pos_y': 10, 'color_hex': RED},
  {'pos_x': 37, 'pos_y': 4, 'color_hex': WHITE},
]

ACE_RED = [
  {'pos_x': 11, 'pos_y': 5, 'color_hex': RED},
  {'pos_x': 11, 'pos_y': 13, 'color_hex': RED},
  {'pos_x': 11, 'pos_y': 16, 'color_hex': WHITE},
  {'pos_x': 15, 'pos_y': 16, 'color_hex': RED},
]

ACE_BLACK = [
  {'pos_x': 11, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 11, 'pos_y': 13, 'color_hex': BLACK},
  {'pos_x': 11, 'pos_y': 16, 'color_hex': WHITE},
  {'pos_x': 15, 'pos_y': 16, 'color_hex': BLACK},
]

TWO_RED = [
  {'pos_x': 8, 'pos_y': 5, 'color_hex': RED},
  {'pos_x': 6, 'pos_y': 9, 'color_hex': WHITE},
  {'pos_x': 13, 'pos_y': 9, 'color_hex': RED},
  {'pos_x': 14, 'pos_y': 17, 'color_hex': RED},
]

TWO_BLACK = [
  {'pos_x': 8, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 6, 'pos_y': 9, 'color_hex': WHITE},
  {'pos_x': 13, 'pos_y': 9, 'color_hex': BLACK},
  {'pos_x': 14, 'pos_y': 17, 'color_hex': BLACK},
]

SEVEN_BLACK = [
  {'pos_x': 5, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 5, 'pos_y': 8, 'color_hex': WHITE},
  {'pos_x': 15, 'pos_y': 8, 'color_hex': WHITE},
  {'pos_x': 13, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 9, 'pos_y': 13, 'color_hex': BLACK},
]

KING_RED = [
  {'pos_x': 8, 'pos_y': 5, 'color_hex': RED},
  {'pos_x': 8, 'pos_y': 16, 'color_hex': RED},
  {'pos_x': 15, 'pos_y': 5, 'color_hex': RED},
  {'pos_x': 15, 'pos_y': 16, 'color_hex': RED},
  {'pos_x': 11, 'pos_y': 5, 'color_hex': WHITE},
  {'pos_x': 11, 'pos_y': 17, 'color_hex': WHITE},
]

KING_BLACK = [
  {'pos_x': 8, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 8, 'pos_y': 16, 'color_hex': BLACK},
  {'pos_x': 15, 'pos_y': 5, 'color_hex': BLACK},
  {'pos_x': 15, 'pos_y': 16, 'color_hex': BLACK},
  {'pos_x': 11, 'pos_y': 5, 'color_hex': WHITE},
  {'pos_x': 11, 'pos_y': 17, 'color_hex': WHITE},
]


ALL_PREDEFINED_PATTERNS = [
    {
        'name': 'Pattern_Empty',
        'output_value': 'EMPTY',
        'pattern': EMPTY
    },  
    {
        'name': 'Pattern_Down',
        'output_value': 'DOWN',
        'pattern': [
            {'pos_x': 2, 'pos_y': 4, 'color_hex': BLACK},
            {'pos_x': 24, 'pos_y': 6, 'color_hex': BLACK},
        ]
    },
    {
        'name': 'Pattern_Ac',
        'output_value': 'Ac',
        'pattern': ACE_BLACK + CLUB
    },       
    {
        'name': 'Pattern_Ad',
        'output_value': 'Ad',
        'pattern': ACE_RED + DIAMOND  
    },    
    {
        'name': 'Pattern_2c',
        'output_value': '2c',
        'pattern': TWO_BLACK + CLUB
    },    
    {
        'name': 'Pattern_2d',
        'output_value': '2d',
        'pattern': TWO_RED + DIAMOND
    },
    {
        'name': 'Pattern_2s',
        'output_value': '2s',
        'pattern': TWO_BLACK + SPADE
    },    
    {
        'name': 'Pattern_2h',
        'output_value': '2h',
        'pattern': TWO_RED + HEART
    },    
    {
        'name': 'Pattern_7c',
        'output_value': '7c',
        'pattern': SEVEN_BLACK + CLUB
    },    
    {
        'name': 'Pattern_Kd',
        'output_value': 'Kd',
        'pattern': KING_RED + DIAMOND
    },
    
]

IMAGE_FOLDER = "screenshots"
IMAGE_FILENAME = "ss.png"
FULL_IMAGE_PATH = os.path.join(IMAGE_FOLDER, IMAGE_FILENAME)

foundation_01 = find_and_report_all_patterns(
    image_path=FULL_IMAGE_PATH,
    rect_start_x=1,
    rect_start_y=1,
    rect_width=48,
    rect_height=23,
    all_patterns=ALL_PREDEFINED_PATTERNS
)

foundation_02 = find_and_report_all_patterns(
    image_path=FULL_IMAGE_PATH,
    rect_start_x=51,
    rect_start_y=1,
    rect_width=48,
    rect_height=23,
    all_patterns=ALL_PREDEFINED_PATTERNS
)

foundation_03 = find_and_report_all_patterns(
    image_path=FULL_IMAGE_PATH,
    rect_start_x=101,
    rect_start_y=1,
    rect_width=48,
    rect_height=23,
    all_patterns=ALL_PREDEFINED_PATTERNS
)

foundation_04 = find_and_report_all_patterns(
    image_path=FULL_IMAGE_PATH,
    rect_start_x=152,
    rect_start_y=1,
    rect_width=48,
    rect_height=23,
    all_patterns=ALL_PREDEFINED_PATTERNS
)

print(f"F01: {foundation_01}")
print(f"F02: {foundation_02}")
print(f"F03: {foundation_03}")
print(f"F04: {foundation_04}")