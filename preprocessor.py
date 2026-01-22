import cv2
import numpy as np

class Preprocessor:
    @staticmethod
    def hsl_color_selection(image):
        """
        Convert to HSL, isolate white and yellow lanes.
        """
        # Convert to HSL color space
        hsl_image = cv2.cvtColor(image, cv2.COLOR_RGB2HLS)
        
        # Define color ranges for white and yellow
        # White: High Lightness
        lower_white = np.array([0, 200, 0])
        upper_white = np.array([255, 255, 255])
        white_mask = cv2.inRange(hsl_image, lower_white, upper_white)
        
        # Yellow: Specific Hue and Saturation
        # Hue is 0-179 in OpenCV. Yellow is around 20-30.
        lower_yellow = np.array([10, 0, 100])
        upper_yellow = np.array([40, 255, 255])
        yellow_mask = cv2.inRange(hsl_image, lower_yellow, upper_yellow)
        
        # Combine masks
        combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
        
        return combined_mask

    @staticmethod
    def perspective_transform(image):
        """
        Warp the image to birds-eye view.
        Returns the warped image and the inverse transformation matrix (Minv).
        """
        img_size = (image.shape[1], image.shape[0])
        
        # Source points - trapezoid on the road
        # Tuned for standard 1280x720 dashboard video
        src = np.float32([
            [585, 460],
            [203, 720],
            [1127, 720],
            [695, 460]
        ])
        
        # Destination points - rectangle
        dst = np.float32([
            [320, 0],
            [320, 720],
            [960, 720],
            [960, 0]
        ])
        
        # Get transform matrix
        M = cv2.getPerspectiveTransform(src, dst)
        # Get inverse transform matrix (for unwarping later)
        Minv = cv2.getPerspectiveTransform(dst, src)
        
        # Warp the image
        warped = cv2.warpPerspective(image, M, img_size, flags=cv2.INTER_LINEAR)
        
        return warped, Minv

    @staticmethod
    def inv_perspective_transform(image, Minv):
        """
        Unwarp the image using Minv.
        """
        img_size = (image.shape[1], image.shape[0])
        unwarped = cv2.warpPerspective(image, Minv, img_size, flags=cv2.INTER_LINEAR)
        return unwarped

