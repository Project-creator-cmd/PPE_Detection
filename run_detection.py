from ppe_violation_tracker import PPEViolationTracker

def main():
    detector = PPEViolationTracker(
        ppe_model_path='ppe.pt',         # downloaded from HuggingFace
        person_model_path='yolov8m.pt',  # auto-downloaded by ultralytics
        violation_threshold=5.0,         # seconds without helmet = alert
        confidence=0.4,
    )

    # Webcam (0 = default camera). Replace 0 with a video path to use a file:
    # e.g. detector.run_on_video('construction_site.mp4')
    detector.run_on_video(0)

if __name__ == "__main__":
    main()
