import cv2
import numpy as np


MIN_MOTION_PIXELS = 2.0
FLOW_CLUSTER_THRESHOLD = 1.0
POSITION_CLUSTER_THRESHOLD = 20
TRACK_MATCH_THRESHOLD = 40
MIN_CLUSTER_PIXELS = 1000


def calculate_motion(previous_gray, gray, return_flow=False):
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray, gray, None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mask = (magnitude > MIN_MOTION_PIXELS).astype(np.uint8) * 255
    hsv = np.zeros((*gray.shape, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 90 / np.pi
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 25, 0, 255).astype(np.uint8)
    flow_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if return_flow:
        return mask, flow_image, flow
    return mask, flow_image


def crop_cluster(frame, cluster):
    min_x, min_y, max_x, max_y = cluster["box"]

    height, width = frame.shape[:2]
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(width - 1, max_x)
    max_y = min(height - 1, max_y)

    return frame[min_y:max_y + 1, min_x:max_x + 1].copy()


def update_cluster_max(cluster_max, cluster, threshold):
    """Keep only the largest cluster inside each spatial (x, y) range."""
    min_x, min_y, max_x, max_y = cluster["box"]

    for entry in cluster_max:
        range_min_x, range_min_y = entry["min"]
        range_max_x, range_max_y = entry["max"]
        overlaps_range = (
            min_x <= range_max_x
            and max_x >= range_min_x
            and min_y <= range_max_y
            and max_y >= range_min_y
        )
        if overlaps_range:
            if cluster["pixels"] > entry["cluster"]["pixels"]:
                entry["min"] = (min_x - threshold, min_y - threshold)
                entry["max"] = (max_x + threshold, max_y + threshold)
                entry["cluster"] = cluster
            return

    cluster_max.append(
        {
            "min": (min_x - threshold, min_y - threshold),
            "max": (max_x + threshold, max_y + threshold),
            "cluster": cluster,
        }
    )


def cluster_flow_pixels(
    flow,
    mask,
    threshold=FLOW_CLUSTER_THRESHOLD,
    position_threshold=POSITION_CLUSTER_THRESHOLD,
    min_cluster_pixels=MIN_CLUSTER_PIXELS,
):
    """Group pixels with similar (horizontal, vertical) motion vectors."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    y_coordinates, x_coordinates = np.nonzero(mask)
    if x_coordinates.size == 0:
        return []

    vectors = flow[y_coordinates, x_coordinates]
    # Quantization is a fast, threshold-based clustering in (u, v) flow space.
    vector_bins = np.rint(vectors / threshold).astype(np.int32)
    _, labels, counts = np.unique(
        vector_bins, axis=0, return_inverse=True, return_counts=True
    )

    cluster_count = counts.size
    min_x = np.full(cluster_count, flow.shape[1], dtype=np.int32)
    min_y = np.full(cluster_count, flow.shape[0], dtype=np.int32)
    max_x = np.zeros(cluster_count, dtype=np.int32)
    max_y = np.zeros(cluster_count, dtype=np.int32)
    np.minimum.at(min_x, labels, x_coordinates)
    np.minimum.at(min_y, labels, y_coordinates)
    np.maximum.at(max_x, labels, x_coordinates)
    np.maximum.at(max_y, labels, y_coordinates)

    sum_u = np.bincount(labels, weights=vectors[:, 0], minlength=cluster_count)
    sum_v = np.bincount(labels, weights=vectors[:, 1], minlength=cluster_count)

    cluster_max = []
    for index in np.flatnonzero(counts >= min_cluster_pixels):
        cluster = {
            "box": (
                int(min_x[index]),
                int(min_y[index]),
                int(max_x[index]),
                int(max_y[index]),
            ),
            "motion": (
                float(sum_u[index] / counts[index]),
                float(sum_v[index] / counts[index]),
            ),
            "pixels": int(counts[index]),
        }
        update_cluster_max(cluster_max, cluster, position_threshold)

    return [entry["cluster"] for entry in cluster_max]


def boxes_are_near(first, second, threshold):
    """Return whether two min/max boxes overlap after adding spatial tolerance."""
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second
    return not (
        first_max_x + threshold < second_min_x
        or second_max_x + threshold < first_min_x
        or first_max_y + threshold < second_min_y
        or second_max_y + threshold < first_min_y
    )


def box_center_distance(first, second):
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second
    first_center = (
        (first_min_x + first_max_x) / 2,
        (first_min_y + first_max_y) / 2,
    )
    second_center = (
        (second_min_x + second_max_x) / 2,
        (second_min_y + second_max_y) / 2,
    )
    return float(
        np.hypot(
            first_center[0] - second_center[0],
            first_center[1] - second_center[1],
        )
    )


class PersistentBoxTracker:
    def __init__(self, match_threshold=TRACK_MATCH_THRESHOLD):
        self.match_threshold = match_threshold
        self.tracks = []
        self.next_id = 1

    def update(self, clusters):
        for track in self.tracks:
            track["frames_without_motion"] += 1

        candidates = []
        for track_index, track in enumerate(self.tracks):
            for cluster_index, cluster in enumerate(clusters):
                if boxes_are_near(
                    track["box"], cluster["box"], self.match_threshold
                ):
                    distance = box_center_distance(track["box"], cluster["box"])
                    candidates.append((distance, track_index, cluster_index))

        matched_tracks = set()
        matched_clusters = set()
        for _, track_index, cluster_index in sorted(candidates):
            if track_index in matched_tracks or cluster_index in matched_clusters:
                continue
            track = self.tracks[track_index]
            cluster = clusters[cluster_index]
            track["box"] = cluster["box"]
            track["motion"] = cluster["motion"]
            track["pixels"] = cluster["pixels"]
            track["frames_without_motion"] = 0
            matched_tracks.add(track_index)
            matched_clusters.add(cluster_index)

        for cluster_index, cluster in enumerate(clusters):
            if cluster_index in matched_clusters:
                continue
            self.tracks.append(
                {
                    "id": self.next_id,
                    "box": cluster["box"],
                    "motion": cluster["motion"],
                    "pixels": cluster["pixels"],
                    "frames_without_motion": 0,
                }
            )
            self.next_id += 1

        return self.tracks


class TrackedForegroundExtractor:
    """Use the camera detection pipeline to return its primary object crop."""

    def __init__(self, previous_gray=None, tracker=None):
        self.previous_gray = previous_gray
        self.tracker = tracker or PersistentBoxTracker()

    def extract(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.previous_gray is None or gray.shape != self.previous_gray.shape:
            self.previous_gray = gray
            self.tracker = PersistentBoxTracker()
            empty = np.zeros(gray.shape, dtype=np.uint8)
            return frame.copy(), empty, np.zeros_like(frame), []

        mask, flow_image, flow = calculate_motion(
            self.previous_gray, gray, return_flow=True
        )
        self.previous_gray = gray

        # This is intentionally the same mask cleanup used by the live camera.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        clusters = cluster_flow_pixels(flow, mask)
        tracks = self.tracker.update(clusters)
        foreground = crop_cluster(frame, tracks[0]) if tracks else frame.copy()
        return foreground, mask, flow_image, tracks


def classify_frame(frame, classifier):
    return classifier.predict(frame)


def run_camera(classifier):
    cap = cv2.VideoCapture(0)
    last_labels = {}
    last_labelsFull = {}
    try:
        if not cap.isOpened():
            print("Could not open camera")
            return last_labels

        success, frame = cap.read()
        if not success:
            print("Could not read initial camera frame")
            return last_labels

        foreground_extractor = TrackedForegroundExtractor(
            previous_gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        )

        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read camera")
                break

            #last_labels = classify_frame(frame, classifier)
            frame2 = frame.copy()
            crpClust, mask, flow_image, tracks = foreground_extractor.extract(
                frame2
            )
            cv2.imshow("Optical Flow", flow_image)

            for track in tracks:
                min_x, min_y, max_x, max_y = track["box"]
                moving = track["frames_without_motion"] == 0
                color = (0, 255, 0) if moving else (0, 255, 255)
                cv2.rectangle(
                    frame, (min_x, min_y), (max_x, max_y), color, 2
                )
                if moving:
                    mean_u, mean_v = track["motion"]
                    label = f"ID {track['id']} u={mean_u:.1f} v={mean_v:.1f}"
                else:
                    label = f"ID {track['id']} static"
                cv2.putText(
                    frame,
                    label,
                    (min_x, max(20, min_y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

            if tracks:
                last_labels = classify_frame(crpClust, classifier)
                last_labelsFull = classify_frame(frame2, classifier)

            crpClust = cv2.resize(crpClust, (800, 600))
            for row, (model_name, label) in enumerate(last_labels.items(), start=1):
                cv2.putText(
                    crpClust,
                    f"{model_name}: {label}",
                    (10, row * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
            for row, (model_name, label) in enumerate(last_labelsFull.items(), start=1):
                cv2.putText(
                    frame,
                    f"{model_name}: {label}",
                    (10, row * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Camera", frame)
            cv2.imshow("Motion Mask", mask)
            cv2.imshow("frame2", crpClust)
            
            cv2.imshow("frame3", frame2)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return last_labels


def main():
    from classifier import Classifier

    return run_camera(Classifier())


if __name__ == "__main__":
    main()
