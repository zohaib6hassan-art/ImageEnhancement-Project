import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_image(input_path):
    """
    Integrated enhancement system: Grayscale -> Gamma Correction -> Histogram Equalization
    """
    # Read as grayscale
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error loading image.")
        return None
    
    # 1. Apply Gamma (Fix Brightness) - gamma=0.8 as per Phase 6
    gamma = 0.8
    enhanced = np.array(255 * (img / 255) ** gamma, dtype='uint8')
    
    # 2. Apply Histogram Equalization (Fix Contrast)
    enhanced = cv2.equalizeHist(enhanced)
    
    return enhanced

# Usage
input_path = '../images/input/input.jpg'
final_output = process_image(input_path)

if final_output is not None:
    # Save
    cv2.imwrite('../images/output/enhanced.jpg', final_output)
    
    # Display comparison
    img_original = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    plt.figure(figsize=(12,5))
    plt.subplot(121), plt.imshow(img_original, cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(final_output, cmap='gray'), plt.title('Enhanced (Gamma + HE)')
    plt.show()
    print("Enhanced image saved to ../images/output/enhanced.jpg")

