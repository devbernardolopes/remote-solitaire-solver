import pygetwindow as pw
import mss
import mss.tools
import cv2
import numpy as np

def capture_window_screenshot(title):
    window = pw.getWindowsWithTitle(title)[0]
    left, top, width, height = window.left, window.top, window.width, window.height
    with mss.mss() as sct:
        # monitor = {"top": top + 81, "left": left + 4, "width": 201, "height": 75} # for 360x800 window (close-up of foundation area) 
        # monitor = {"top": 20, "left": 4, "width": 200, "height": 154}
        # monitor = {"top": top, "left": left, "width": 360, "height": 800}
        monitor = {"top": top + 81, "left": left + 4, "width": 353, "height": 550} # for 360x800 window (close-up of tableau area)
        
        sct_img = sct.grab(monitor)
        img = np.array(sct_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

screen = capture_window_screenshot("SM-A035F")
cv2.imwrite("screenshots/ss.png", screen)