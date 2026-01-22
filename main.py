import os
from moviepy.editor import VideoFileClip
from lane_detector import LaneDetector

def main():
    input_video_path = 'project_video.mp4'
    output_video_path = 'output_video.mp4'
    
    if not os.path.exists(input_video_path):
        print(f"Error: Input video not found at {input_video_path}")
        return

    lane_detector = LaneDetector()

    print(f"Processing video: {input_video_path}...")
    clip = VideoFileClip(input_video_path)
    # clip = clip.subclip(0, 5) # Process first 5 seconds for testing
    output_clip = clip.fl_image(lane_detector.process_frame)
    output_clip.write_videofile(output_video_path, audio=False)
    print(f"Done! Output saved to {output_video_path}")

if __name__ == "__main__":
    main()
