import cv2
import numpy as np


MIN_MOTION_PIXELS = 2.0
MIN_REGION_PIXELS = 500
MIN_FRAGMENT_PIXELS = 50
REGION_BRIDGE_DISTANCE = 32
REGION_MOTION_TOLERANCE = 1.5
TRACK_MATCH_THRESHOLD = 80
TRACK_MAX_AGE = 15
TRACK_MIN_HITS = 2
TRACK_MIN_IOU = 0.05


def calculate_motion(
    previous_gray,
    gray,
    return_flow=False,
    compensate_camera_motion=False,
):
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

    # Camera movement creates nearly the same flow over the complete image.
    # Estimate that dominant movement from a sparse sample and keep only the
    # residual flow caused by independently moving objects.
    residual_flow = flow
    if compensate_camera_motion:
        flow_sample = flow[::8, ::8].reshape(-1, 2)
        camera_motion = np.median(flow_sample, axis=0)
        residual_flow = flow - camera_motion

    magnitude, angle = cv2.cartToPolar(
        residual_flow[..., 0], residual_flow[..., 1]
    )
    mask = (magnitude > MIN_MOTION_PIXELS).astype(np.uint8) * 255
    hsv = np.zeros((*gray.shape, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 90 / np.pi
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 25, 0, 255).astype(np.uint8)
    flow_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if return_flow:
        return mask, flow_image, residual_flow
    return mask, flow_image


def crop_cluster(frame, cluster):
    min_x, min_y, max_x, max_y = cluster["box"]

    height, width = frame.shape[:2]
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(width - 1, max_x)
    max_y = min(height - 1, max_y)

    return frame[min_y:max_y + 1, min_x:max_x + 1].copy()


def box_area(box):
    min_x, min_y, max_x, max_y = box
    return (max_x - min_x + 1) * (max_y - min_y + 1)


def box_contains(outer, inner):
    outer_min_x, outer_min_y, outer_max_x, outer_max_y = outer
    inner_min_x, inner_min_y, inner_max_x, inner_max_y = inner
    return (
        outer_min_x <= inner_min_x
        and outer_min_y <= inner_min_y
        and outer_max_x >= inner_max_x
        and outer_max_y >= inner_max_y
    )


def box_gap_distance(first, second):
    """Return the shortest distance between two box boundaries."""
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second
    horizontal_gap = max(
        first_min_x - second_max_x - 1,
        second_min_x - first_max_x - 1,
        0,
    )
    vertical_gap = max(
        first_min_y - second_max_y - 1,
        second_min_y - first_max_y - 1,
        0,
    )
    return float(np.hypot(horizontal_gap, vertical_gap))


def suppress_nested_regions(regions):
    """Keep the outer region whenever one detection encloses another."""
    kept = []
    for region in sorted(
        regions, key=lambda item: box_area(item["box"]), reverse=True
    ):
        if any(box_contains(outer["box"], region["box"]) for outer in kept):
            continue
        kept.append(region)
    return kept


def detect_motion_regions(
    flow,
    mask,
    min_region_pixels=MIN_REGION_PIXELS,
    bridge_distance=REGION_BRIDGE_DISTANCE,
    motion_tolerance=REGION_MOTION_TOLERANCE,
    return_mask=False,
):
    """Merge nearby, similarly moving fragments into spatial detections."""
    if min_region_pixels < 1:
        raise ValueError("min_region_pixels must be positive")
    if bridge_distance < 0 or motion_tolerance < 0:
        raise ValueError("bridge settings must not be negative")

    component_count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    fragments = []
    fragment_limit = min(MIN_FRAGMENT_PIXELS, min_region_pixels)
    for component in range(1, component_count):
        x, y, width, height, area = statistics[component]
        if area < fragment_limit:
            continue

        y_coordinates, x_coordinates = np.where(labels == component)
        mean_u = float(np.mean(flow[y_coordinates, x_coordinates, 0]))
        mean_v = float(np.mean(flow[y_coordinates, x_coordinates, 1]))
        fragments.append(
            {
                "component": component,
                "box": (
                    int(x),
                    int(y),
                    int(x + width - 1),
                    int(y + height - 1),
                ),
                "motion": (mean_u, mean_v),
                "pixels": int(area),
                "points": np.column_stack((x_coordinates, y_coordinates)),
            }
        )

    parents = list(range(len(fragments)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first_index, first in enumerate(fragments):
        for second_index in range(first_index + 1, len(fragments)):
            second = fragments[second_index]
            gap = box_gap_distance(first["box"], second["box"])
            motion_difference = float(
                np.linalg.norm(
                    np.subtract(first["motion"], second["motion"])
                )
            )
            if gap <= bridge_distance and motion_difference <= motion_tolerance:
                union(first_index, second_index)

    grouped_fragments = {}
    for index, fragment in enumerate(fragments):
        grouped_fragments.setdefault(find(index), []).append(fragment)

    bridged_mask = mask.copy()
    regions = []
    for group in grouped_fragments.values():
        pixels = sum(fragment["pixels"] for fragment in group)
        if pixels < min_region_pixels:
            continue

        points = np.concatenate([fragment["points"] for fragment in group])
        if len(group) > 1:
            hull = cv2.convexHull(points.astype(np.int32))
            cv2.fillConvexPoly(bridged_mask, hull, 255)

        min_x = min(fragment["box"][0] for fragment in group)
        min_y = min(fragment["box"][1] for fragment in group)
        max_x = max(fragment["box"][2] for fragment in group)
        max_y = max(fragment["box"][3] for fragment in group)
        mean_u = sum(
            fragment["motion"][0] * fragment["pixels"]
            for fragment in group
        ) / pixels
        mean_v = sum(
            fragment["motion"][1] * fragment["pixels"]
            for fragment in group
        ) / pixels
        regions.append(
            {
                "box": (min_x, min_y, max_x, max_y),
                "motion": (mean_u, mean_v),
                "pixels": pixels,
            }
        )

    regions = suppress_nested_regions(regions)
    if return_mask:
        return regions, bridged_mask
    return regions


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


def box_iou(first, second):
    """Return intersection over union for two inclusive min/max boxes."""
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second
    intersection_width = max(
        0, min(first_max_x, second_max_x) - max(first_min_x, second_min_x) + 1
    )
    intersection_height = max(
        0, min(first_max_y, second_max_y) - max(first_min_y, second_min_y) + 1
    )
    intersection = intersection_width * intersection_height
    first_area = (first_max_x - first_min_x + 1) * (
        first_max_y - first_min_y + 1
    )
    second_area = (second_max_x - second_min_x + 1) * (
        second_max_y - second_min_y + 1
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def shift_box(box, movement):
    """Move a box by a floating-point (x, y) prediction."""
    offset_x, offset_y = (int(round(value)) for value in movement)
    min_x, min_y, max_x, max_y = box
    return (
        min_x + offset_x,
        min_y + offset_y,
        max_x + offset_x,
        max_y + offset_y,
    )


class PersistentBoxTracker:
    def __init__(
        self,
        match_threshold=TRACK_MATCH_THRESHOLD,
        max_age=TRACK_MAX_AGE,
        min_hits=TRACK_MIN_HITS,
        min_iou=TRACK_MIN_IOU,
    ):
        self.match_threshold = match_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_iou = min_iou
        self.tracks = []
        self.next_id = 1

    def update(self, detections):
        for track in self.tracks:
            track["frames_without_motion"] += 1

        candidates = []
        for track_index, track in enumerate(self.tracks):
            predicted_box = shift_box(track["box"], track["velocity"])
            for detection_index, detection in enumerate(detections):
                overlap = box_iou(predicted_box, detection["box"])
                distance = box_center_distance(predicted_box, detection["box"])
                if overlap < self.min_iou and distance > self.match_threshold:
                    continue
                # Prefer overlapping boxes, then the closest predicted center.
                score = (1.0 - overlap) + distance / self.match_threshold
                candidates.append(
                    (score, track_index, detection_index)
                )

        matched_tracks = set()
        matched_detections = set()
        for _, track_index, detection_index in sorted(candidates):
            if (
                track_index in matched_tracks
                or detection_index in matched_detections
            ):
                continue
            track = self.tracks[track_index]
            detection = detections[detection_index]
            old_min_x, old_min_y, old_max_x, old_max_y = track["box"]
            new_min_x, new_min_y, new_max_x, new_max_y = detection["box"]
            old_center = (
                (old_min_x + old_max_x) / 2,
                (old_min_y + old_max_y) / 2,
            )
            new_center = (
                (new_min_x + new_max_x) / 2,
                (new_min_y + new_max_y) / 2,
            )
            measured_velocity = (
                new_center[0] - old_center[0],
                new_center[1] - old_center[1],
            )
            previous_velocity = track["velocity"]
            track["velocity"] = (
                0.5 * previous_velocity[0] + 0.5 * measured_velocity[0],
                0.5 * previous_velocity[1] + 0.5 * measured_velocity[1],
            )
            track["box"] = detection["box"]
            track["motion"] = detection["motion"]
            track["pixels"] = detection["pixels"]
            track["frames_without_motion"] = 0
            track["hits"] += 1
            track["confirmed"] = track["hits"] >= self.min_hits
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        for track_index, track in enumerate(self.tracks):
            if track_index not in matched_tracks:
                track["velocity"] = tuple(
                    value * 0.75 for value in track["velocity"]
                )

        self.tracks = [
            track
            for track in self.tracks
            if track["frames_without_motion"] <= self.max_age
        ]

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            self.tracks.append(
                {
                    "id": self.next_id,
                    "box": detection["box"],
                    "motion": detection["motion"],
                    "pixels": detection["pixels"],
                    "velocity": detection["motion"],
                    "frames_without_motion": 0,
                    "hits": 1,
                    "confirmed": self.min_hits <= 1,
                }
            )
            self.next_id += 1

        # A stale inner track can briefly survive after detections merge into
        # one outer region. Never expose both nested boxes to the UI.
        non_nested_tracks = []
        ordered_tracks = sorted(
            self.tracks,
            key=lambda track: (
                track["frames_without_motion"] == 0,
                box_area(track["box"]),
            ),
            reverse=True,
        )
        for track in ordered_tracks:
            if any(
                box_contains(existing["box"], track["box"])
                or box_contains(track["box"], existing["box"])
                for existing in non_nested_tracks
            ):
                continue
            non_nested_tracks.append(track)
        self.tracks = non_nested_tracks

        return [track for track in self.tracks if track["confirmed"]]


class TrackedForegroundExtractor:
    """Use the camera detection pipeline to return its primary object crop."""

    def __init__(
        self,
        previous_gray=None,
        tracker=None,
        compensate_camera_motion=False,
    ):
        self.previous_gray = previous_gray
        self.tracker = tracker or PersistentBoxTracker()
        self.compensate_camera_motion = compensate_camera_motion

    def extract(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.previous_gray is None or gray.shape != self.previous_gray.shape:
            self.previous_gray = gray
            self.tracker = PersistentBoxTracker()
            empty = np.zeros(gray.shape, dtype=np.uint8)
            return frame.copy(), empty, np.zeros_like(frame), []

        mask, flow_image, flow = calculate_motion(
            self.previous_gray,
            gray,
            return_flow=True,
            compensate_camera_motion=self.compensate_camera_motion,
        )
        self.previous_gray = gray

        # This is intentionally the same mask cleanup used by the live camera.
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

        detections, mask = detect_motion_regions(
            flow, mask, return_mask=True
        )
        tracks = self.tracker.update(detections)
        primary_track = max(
            tracks,
            key=lambda track: (
                track["frames_without_motion"] == 0,
                track["pixels"],
                track["hits"],
            ),
            default=None,
        )
        foreground = (
            crop_cluster(frame, primary_track)
            if primary_track is not None
            else frame.copy()
        )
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
            previous_gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            compensate_camera_motion=True,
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
