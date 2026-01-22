from moviepy.editor import VideoFileClip

clip = VideoFileClip("output_video.mp4")
frame = clip.get_frame(5) # Get frame at 5 seconds
from PIL import Image
im = Image.fromarray(frame)
im.save("output_screenshot.jpg")
