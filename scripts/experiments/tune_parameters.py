import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import cv2
import numpy as np


# -----------------------------------------
# 1. MAIN IMAGE PROCESSING FUNCTION (Keep the algorithm unchanged)
# -----------------------------------------
def crop_and_smooth_borders(img_np, threshold=15, blur_kernel=51, erosion_iters=3):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 1. Initial rough threshold (might have holes inside dark lesions)
    _, rough_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # 2. OUTSIDE-IN DETECTION: Find only the outermost boundary
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create a brand new, completely black mask
    solid_mask = np.zeros_like(rough_mask)

    if contours:
        # Find the largest external boundary (the circular lens)
        largest_contour = max(contours, key=cv2.contourArea)

        # 3. SOLID FILL: Draw the contour and fill everything inside it with white (thickness=-1)
        # This completely ignores and overwrites any dark spots inside the lesion!
        cv2.drawContours(solid_mask, [largest_contour], 0, 255, -1)

        # Now we calculate bounding box using our perfect solid mask
        x, y, w, h = cv2.boundingRect(largest_contour)
        img_cropped = img_np[y : y + h, x : x + w]
        mask_cropped = solid_mask[y : y + h, x : x + w]
    else:
        img_cropped = img_np.copy()
        mask_cropped = solid_mask.copy()

    # 4. Proceed with Erosion (to fix vignetting) using the solid_mask
    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(mask_cropped, kernel, iterations=erosion_iters)

    # Calculate mean color from the skin area
    skin_pixels = img_cropped[eroded_mask == 255]
    if len(skin_pixels) > 0:
        mean_val = skin_pixels.mean(axis=0)
    else:
        mean_val = np.array([0, 0, 0])

    mean_canvas = np.full(img_cropped.shape, mean_val, dtype=np.uint8)

    # Ensure blur kernel is odd
    blur_kernel = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1

    # 5. Alpha Blending
    alpha = cv2.GaussianBlur(eroded_mask, (blur_kernel, blur_kernel), 0)
    alpha_3d = alpha.astype(float) / 255.0
    alpha_3d = np.expand_dims(alpha_3d, axis=-1)

    blended = (img_cropped.astype(float) * alpha_3d) + (
        mean_canvas.astype(float) * (1.0 - alpha_3d)
    )
    return blended.astype(np.uint8)


# -----------------------------------------
# 2. INTERACTIVE DRAG AND DROP INTERFACE (OPENCV GUI)
# -----------------------------------------
def nothing(x):
    """Dummy function needed for OpenCV trackbar"""
    pass


def interactive_tuner(image_path):
    if not os.path.exists(image_path):
        print(f"Image not found at: {image_path}")
        return

    # Fix Qt/Wayland error on Linux
    os.environ["QT_QPA_PLATFORM"] = "xcb"

    # Read original image using OpenCV (Default is BGR)
    img_bgr = cv2.imread(image_path)
    # Convert to RGB to pass into processing function (because standard pipeline function uses RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Initialize OpenCV window
    window_name = "Interactive Parameter Tuner (Press Q to Exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 800)

    # Display image once to force OpenCV to create Window instance before creating Trackbar (Fix Null Pointer)
    cv2.imshow(window_name, img_bgr)
    cv2.waitKey(1)

    # --- CREATE TRACKBARS ---
    # Syntax: Trackbar_name, Window_name, Default_value, Max_value, Callback_function
    cv2.createTrackbar("Threshold", window_name, 15, 100, nothing)
    cv2.createTrackbar("Erosion", window_name, 4, 15, nothing)
    # Blur kernel max is 151. Trackbar runs from 0 to 75.
    # We will calculate Blur Kernel = (Trackbar value * 2) + 1 to always get an odd number.
    cv2.createTrackbar("Blur Size", window_name, 25, 75, nothing)

    print("Opened interactive window. Please drag the sliders at the top.")
    print("Press 'q' or 'ESC' on the keyboard to exit the program.")

    # Continuous image update loop
    while True:
        # 1. Get current parameters from trackbar
        thresh_val = cv2.getTrackbarPos("Threshold", window_name)
        erosion_val = cv2.getTrackbarPos("Erosion", window_name)
        blur_val = cv2.getTrackbarPos("Blur Size", window_name)

        # Transform Blur size to always be an odd number (1, 3, 5,..., 151)
        actual_blur_kernel = (blur_val * 2) + 1

        # 2. Call processing function with new parameters
        processed_rgb = crop_and_smooth_borders(
            img_rgb, threshold=thresh_val, erosion_iters=erosion_val, blur_kernel=actual_blur_kernel
        )

        # 3. Convert back to BGR for OpenCV to display correct colors
        processed_bgr = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR)

        # 4. Display current parameters on the top left of the image for easy memorization
        text = f"Thresh:{thresh_val} | Erosion:{erosion_val} | Blur:{actual_blur_kernel}"
        cv2.putText(processed_bgr, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 5. Display image
        cv2.imshow(window_name, processed_bgr)

        # Listen for key press: 'q' or 'ESC' (27) button to exit loop
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    # Cleanup windows on exit
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Enter your test image path here
    TEST_IMAGE_PATH = (
        r"/media/dunhan/Extreme SSD/pre-thesis/data/2019/sample_dataset/train/ISIC_0068343.jpg"
    )
    interactive_tuner(TEST_IMAGE_PATH)
