from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from combat_robot.perception.distance_runtime import DistanceObservation
from combat_robot.perception.types import Detection

from .serial_comm import CommandRecord, SerialComm


class MotionAction(str, Enum):
    SEARCH = "search"
    ORBIT = "orbit"
    APPROACH_ARC = "approach_arc"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    FORWARD = "forward"
    BACKWARD = "backward"
    STOP = "stop"
    LOCKED = "locked"
    ERROR = "error"


@dataclass(frozen=True)
class VisualServoConfig:
    center_deadband_px: float = 45.0
    turn_step_ms: int = 300
    min_turn_step_ms: int = 60
    turn_full_offset_ratio: float = 0.35
    forward_step_ms: int = 400
    fine_forward_step_ms: int = 180
    search_step_ms: int = 300
    orbit_step_ms: int = 300
    orbit_speed: int = 18
    orbit_turn: int = 70
    orbit_forward_bias_deg: int = 15
    orbit_left_angle_deg: int | None = None
    orbit_right_angle_deg: int | None = None
    orbit_radius_adjust_deg: int = 20
    orbit_recenter_deadband_ratio: float = 0.07
    orbit_recenter_deadband_min_px: float = 0.0
    label_orbit_coarse_after_steps: int = 24
    label_orbit_coarse_step_ms: int = 280
    label_orbit_coarse_speed: int = 18
    label_refine_orbit_step_ms: int = 0
    label_refine_orbit_speed: int = 0
    label_refine_orbit_turn: int = 0
    # Degrees swept by one full orbit_step_ms arc (board-measured: the
    # mv260,24,125,900 arc covers about 45 degrees around the pillar).
    orbit_full_step_deg: float = 45.0
    # Label view refinement: pick the orbit direction from the measured text
    # tilt sign and scale the step to the tilt magnitude, instead of always
    # continuing in the search direction with a fixed 450 ms (~22 deg) step
    # that regularly jumped across the +/-8 deg frontal window.
    label_refine_tilt_min_deg: float = 3.0
    label_refine_min_step_ms: int = 110
    label_refine_tilt_step_gain: float = 0.55
    label_refine_flip_confirm_frames: int = 2
    label_refine_tilt_clockwise_when_positive: bool = True
    # After the label just disappeared mid-orbit, step back once (reversed
    # refine step) to recover it instead of blindly orbiting further away.
    label_backstep_on_loss_enabled: bool = True
    label_backstep_recent_steps: int = 2
    label_backstep_min_seen_frames: int = 1
    label_backstep_cooldown_steps: int = 8
    # Blind orbit steps (pillar not detected) have zero visual feedback, so
    # they use a reduced step to halve open-loop drift per step.
    blind_orbit_step_scale: float = 0.5
    # Half-steps apply while the pillar/label was seen recently (precision
    # near the target window); after this many consecutive blind steps the
    # orbit reverts to full steps for coverage, otherwise a fixed half-step
    # cadence can alias with periodic detection dropouts and keep missing
    # the label window revolution after revolution.
    blind_orbit_half_step_limit: int = 10
    # Bounded blind orbit (expert fix 2026-07-06): after this many
    # consecutive blind arcs with zero pillar sightings, stop TRANSLATING
    # and rotate in place to re-find the pillar instead. Open-loop blind
    # arc chains grow the ring radius without bound -- sweep evidence: 14 of
    # 120 shipped sweep cases walked into actual wall contact (the sim's
    # 16 cm center clamp) during exactly such chains. In-place rotation
    # cannot hit a wall; translation resumes once the pillar is seen again
    # (orbit_around_pillar resets the streak). 0 disables (legacy).
    blind_orbit_max_translation_steps: int = 0
    # SCAN_QR: when the code cannot be decoded because the robot is too
    # close (clipped or frame-filling qr/gong), back up a bounded number of
    # times so the full code fits in the frame again.
    qr_too_close_backoff_ms: int = 260
    qr_too_close_max_backoffs: int = 3
    qr_too_close_edge_margin_px: float = 3.0
    qr_too_close_height_ratio: float = 0.55
    qr_gong_too_close_area_ratio: float = 0.55
    wall_escape_step_ms: int = 180
    pillar_stop_area: float = 22000.0
    label_fallback_stop_area: float = 4200.0
    gong_stop_area: float = 26000.0
    thrust_gong_stop_area: float = 500000.0
    gong_stop_area_ratio: float = 0.0
    thrust_gong_stop_area_ratio: float = 0.0
    max_stop_area_ratio: float = 0.88
    min_conf: float = 0.10
    label_min_conf: float = 0.30
    pillar_stop_distance_cm: float = 45.0
    pillar_standoff_min_cm: float = 35.0
    pillar_standoff_max_cm: float = 50.0
    wall_safety_enabled: bool = True
    wall_safety_distance_cm: float = 28.0
    wall_soft_limit_enabled: bool = False
    wall_soft_slow_distance_cm: float = 40.0
    wall_soft_escape_distance_cm: float = 25.0
    wall_soft_forward_cap_ms: int = 180
    wall_stale_fallback_enabled: bool = True
    wall_stale_max_age_frames: int = 30
    wall_stale_forward_decay_cm_per_100ms: float = 6.0
    wall_unknown_forward_cap_after_steps: int = 3
    # --- Wall escape maneuver (expert fix 2026-07-06) ----------------------
    # The wall estimate comes from the FRONT camera only, so every timed
    # backward (`bw`) drives blind toward an unmeasured rear wall (board
    # evidence: sweeps reached min_wall 16 cm despite a 38 cm escape
    # threshold, mostly via chained bw escapes). When enabled, an escape
    # spends a small blind-backward budget for immediate clearance, then
    # rotates out ~90 deg and leaves with ONE calibrated straight drive --
    # the only motion family that is both calibrated and camera-observed.
    # The budget refills whenever a fresh wall observation arrives.
    wall_escape_turn_out_enabled: bool = False
    wall_escape_blind_backward_budget_ms: int = 600
    wall_escape_turn_out_ms: int = 700
    wall_escape_turn_out_forward_ms: int = 400
    # Commanded self-rotation (deg) after which a stale front-wall estimate
    # describes a heading the camera no longer faces and must be dropped
    # instead of decayed. 0 disables the check (legacy behavior).
    wall_stale_max_turn_deg: float = 0.0
    # Timed-turn calibration used to convert cw/cc milliseconds into degrees
    # for the rotation bookkeeping above (board: 700 ms ~= 90 deg).
    ninety_turn_equivalent_ms: int = 700
    # --- Coarse pose guard (expert fix 2026-07-06, round 4) ----------------
    # Orientation-free wall floor for orbit motion. The pillar sits at the
    # exact field center, so the robot's distance r to the pillar center
    # bounds the nearest wall from below: margin >= field_half - r. r is
    # anchored from the pillar bbox height with the calibrated focal length
    # (d = f * H / h_px; needs no distance model, works in every dropout
    # mode as long as YOLO sees the pillar) and dead-reckoned through blind
    # stretches from the calibrated command set (orbit arcs preserve the
    # pillar-center radius at about 45 deg per 900 ms). The guard only ever
    # SHORTENS or STOPS motion, never permits it, so pose error degrades to
    # over-caution, not danger.
    pose_guard_enabled: bool = False
    pose_guard_pillar_height_mm: float = 370.0
    pose_guard_field_half_cm: float = 125.0
    pose_guard_robot_radius_cm: float = 30.0
    # bbox range is camera -> pillar face; add pillar half depth + camera
    # setback from the robot center to get center-to-center distance.
    pose_guard_range_offset_cm: float = 23.0
    pose_guard_pixels_per_degree: float = 19.7
    pose_guard_max_uncertainty_cm: float = 35.0
    pose_guard_slow_margin_cm: float = 12.0
    pose_guard_stop_margin_cm: float = 5.0
    # Legacy compatibility field; the current orbit pose guard uses a
    # pillar-centered arc and does not read this value.
    pose_guard_orbit_pivot_ahead_cm: float = 44.0
    pose_guard_anchor_min_conf: float = 0.30
    # Focal length used by the bbox-range anchor. 0 = use the calibrated
    # camera_focal_length_px. The visual simulator overrides this with its
    # own synthetic-camera focal so pose-guard validation matches its
    # geometry.
    pose_guard_focal_px: float = 0.0
    # Width-based fallback anchor for close range, where the 37 cm pillar is
    # vertically clipped by the frame. Uses the LARGEST cross-section width
    # (18 cm of the 18x15 pillar) so range is over- rather than under-
    # estimated: pose error degrades to over-caution.
    pose_guard_pillar_width_mm: float = 180.0
    max_forward_steps_without_area_growth: int = 5
    min_area_growth_ratio: float = 0.02
    max_forward_step_ms: int = 400
    forward_step_growth_ms: int = 80
    forward_stable_growth_frames: int = 2
    close_height_ratio: float = 0.52
    close_width_ratio: float = 0.20
    close_area_ratio: float = 0.11
    # Suppress cc<->cw thrash: flipping turn direction requires the offset to
    # exceed deadband * this ratio; otherwise hold with `st`.
    direction_flip_deadband_ratio: float = 2.0
    direction_flip_confirm_frames: int = 2
    # External distance model trust policy: only fresh observations are
    # allowed to gate motion, and a distance stop needs consecutive
    # confirmations before it is accepted.
    distance_trust_max_age_frames: int = 2
    distance_stop_confirm_frames: int = 2
    # Visual-close stop needs at least this many cues (height/width/area) or
    # clipping plus a meaningful area, sustained for consecutive frames.
    visual_close_min_cues: int = 2
    visual_close_confirm_frames: int = 2
    # During final gong alignment, require a few centered frames before each
    # forward step so delayed camera frames do not turn into sideways motion.
    fine_forward_stable_frames_required: int = 1
    fine_steer_speed: int = 24
    gong_steer_speed: int = 0
    fine_steer_turn_max: int = 260
    # Stale-feedback divergence breaker: with a multi-frame camera pipeline
    # delay (the 2026-07-07 board log shows the scene still sweeping 4 frames
    # AFTER `st`), issuing a new same-direction alignment turn every frame
    # while |offset| keeps GROWING is a delayed-feedback runaway (f69-f77:
    # offset -13px -> +772px under monotonically escalating corrections).
    # After this many consecutive same-direction turns without an observed
    # improvement, spend one frame stopped so the pipeline catches up.
    # 0 disables.
    align_stale_hold_after: int = 2
    # Label refine decisiveness: below this frontality score the text-tilt
    # sign is unreliable (side/near-side strokes), so tilt-based direction
    # changes are skipped and the orbit continues in the current direction.
    # <= 0 disables (legacy tilt behavior at any frontality).
    label_refine_tilt_min_frontality: float = 0.75
    # Below this frontality the view is far from frontal: take the FULL
    # calibrated orbit step instead of the short refine step, committing
    # through the side-view basin instead of oscillating around it.
    label_refine_far_frontality: float = 0.35
    fine_steer_max_offset_ratio: float = 0.45
    calibrated_forward_enabled: bool = False
    calibrated_forward_angle: int = 0
    calibrated_forward_speed: int = 50
    calibrated_forward_turn: int = 0
    calibrated_forward_reference_speed: int = 50
    # Per-speed straight-drive calibration profiles as (speed, angle, turn).
    # Mecanum drift is NOT linear in speed (board 2026-07-05 calibration:
    # speeds 20-40 track straight with mv0, speed 50 needs mv347,...,-40), so
    # a profile is only applied when the commanded speed is within
    # `calibrated_forward_speed_tolerance` of a measured profile speed.
    # Outside that window no compensation is injected. When empty and
    # `calibrated_forward_enabled` is true, one legacy profile is synthesized
    # from the calibrated_forward_* fields above.
    calibrated_forward_profiles: tuple[tuple[int, int, int], ...] = field(default_factory=tuple)
    calibrated_forward_speed_tolerance: int = 7
    strafe_left_angle: int = 90
    strafe_right_angle: int = 270
    # Sibling-switch frontal reposition: pure lateral step (turn=0) that
    # keeps the robot FACING the gong wall while it translates in front of
    # the sibling gong, so the eventual approach and QR scan stay frontal.
    # A turn-and-approach from QR-scan range runs almost parallel to a
    # same-wall sibling and clips the wall (board symptom 2026-07-07).
    sibling_strafe_step_ms: int = 320
    sibling_strafe_speed: int = 16
    # --- Gong align-then-commit ------------------------------------------
    # Real-board evidence (gong_twitch_check 2026-07-05) showed that forward
    # arcs (mv0,speed,turn,ms) slip laterally about half the forward travel
    # when turn != 0, so every arc step pushed the gong further off-center
    # while cw pulses clawed it back: a non-converging zigzag. The gong
    # approach therefore uses only the two trusted primitives: pure timed
    # rotation to align, then a calibrated straight commit with no visual
    # steering. Arc steering toward the gong stays disabled unless a
    # (speed, turn) arc profile has been physically calibrated.
    gong_commit_enabled: bool = True
    gong_arc_steer_enabled: bool = False
    gong_align_deadband_px: float = 60.0
    gong_align_confirm_frames: int = 2
    gong_recommit_confirm_frames: int = 1
    gong_commit_far_ms: int = 1000
    gong_commit_mid_ms: int = 550
    gong_commit_near_ms: int = 220
    gong_commit_far_area_ratio: float = 0.04
    gong_commit_near_area_ratio: float = 0.10
    # --- Image-based anti-wall-scrape guard (2026-07-07) -----------------
    # Uses only per-frame detection geometry, never the noisy front-wall
    # distance estimate. Two independent signals on the wall-mounted gong:
    #  * aspect: the gong plate is round; a frontal view gives bbox
    #    width/height near 1.0, an oblique wall-grazing view compresses the
    #    width (aspect ~ cos(incidence); 0.72 ~ 44 deg incidence).
    #  * edge hug: during approach the gong persistently sits near one frame
    #    edge on the same side - the heading is nearly parallel to the gong
    #    wall and forward commits scrape it.
    gong_view_guard_enabled: bool = True
    gong_view_guard_min_area_ratio: float = 0.02
    gong_view_min_aspect_ratio: float = 0.72
    gong_view_aspect_confirm_frames: int = 2
    gong_edge_hug_margin_ratio: float = 0.05
    gong_edge_hug_confirm_frames: int = 3
    # The scrape spiral shows the hug only INTERMITTENTLY (turn re-centers
    # the image, the next forward drifts it back to the edge), so hug events
    # tolerate short gaps instead of requiring strictly consecutive frames.
    # The count resets only after this many non-hug frames in a row.
    gong_edge_hug_reset_gap_frames: int = 2
    gong_view_guard_strafe_ms: int = 300
    gong_view_guard_strafe_speed: int = 16
    gong_view_guard_backoff_ms: int = 350
    gong_view_guard_max_actions: int = 8
    # QR can be detected long before it is decodable. Treat it as a proxy
    # approach target until it occupies enough of the frame, then enter
    # SCAN_QR. Ratio is preferred so 1920x1080 and 640x480 behave similarly.
    qrcode_scan_stop_area: float = 12000.0
    qrcode_scan_stop_area_ratio: float = 0.008
    qrcode_approach_step_ms: int = 550
    # --- Pillar align-then-commit ----------------------------------------
    # Pillar approach now follows the same trusted pattern as gong approach:
    # pure timed rotation to align, then a calibrated straight drive. This
    # avoids lots of short stop/turn/forward pulses before orbiting.
    pillar_commit_enabled: bool = False
    pillar_align_deadband_px: float = 0.0
    pillar_align_confirm_frames: int = 1
    pillar_commit_far_ms: int = 550
    pillar_commit_mid_ms: int = 420
    pillar_commit_near_ms: int = 220
    pillar_commit_far_distance_cm: float = 65.0
    pillar_commit_near_distance_cm: float = 48.0
    pillar_commit_distance_margin_cm: float = 5.0
    # --- QR-metric final blind commit --------------------------------------
    # Both calibrations default to 0 (= unknown), which keeps the blind
    # commit disabled until the camera focal length and the physical QR side
    # length have been measured (scripts/phase22_focal_calibration.py).
    gong_blind_commit_enabled: bool = True
    camera_focal_length_px: float = 0.0
    qr_code_side_mm: float = 0.0
    gong_blind_commit_max_distance_mm: float = 600.0
    attack_standoff_chop_mm: float = 250.0
    attack_standoff_thrust_mm: float = 120.0
    # Board 2026-07-05: mv347,50,-40,1000 travelled 53 cm -> 530 mm/s.
    calibrated_forward_mm_per_s: float = 530.0
    blind_commit_min_ms: int = 150
    blind_commit_max_ms: int = 1200
    fine_turn_control_enabled: bool = False
    fine_turn_speed: int = 0
    fine_turn_step_ms: int = 120
    fine_turn_min_turn: int = 18
    fine_turn_max_turn: int = 120
    gong_center_deadband_px: float = 0.0
    qr_view_step_ms: int = 160
    qr_view_speed: int = 14
    qr_view_turn: int = 90
    qr_view_center_deadband_ratio: float = 0.75
    qr_view_tilt_threshold_deg: float = 10.0
    qr_view_wall_escape_distance_cm: float = 38.0
    qr_mismatch_backoff_ms: int = 550
    qr_mismatch_search_step_ms: int = 260
    # Require the distance model's red bbox to overlap the selected YOLO
    # target before its pillar distance may stop the approach.
    distance_feature_min_overlap: float = 0.30
    # Monocular visual distance from the selected YOLO pillar bbox. Samples are
    # (bbox_distance_key, distance_cm), calibrated from fixed-camera images.
    pillar_bbox_distance_enabled: bool = False
    pillar_bbox_distance_samples: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    allow_pillar_forward_steer_without_distance: bool = False


@dataclass(frozen=True)
class MotionDecision:
    action: MotionAction
    reason: str
    command: str | None = None
    target_cls: str | None = None
    offset_px: float | None = None
    area: float | None = None


class MotionPrimitives:
    """Dry-run friendly visual servo primitives.

    The methods make one bounded motion decision at a time. They never emit an
    unbounded movement command, which keeps later state-machine failures from
    becoming continuous robot motion.
    """

    def __init__(self, robot: SerialComm, config: VisualServoConfig | None = None):
        self.robot = robot
        self.config = config or VisualServoConfig()
        self._last_forward_area_by_cls: dict[str, float] = {}
        self._stagnant_forward_steps_by_cls: dict[str, int] = {}
        self._forward_stable_steps_by_cls: dict[str, int] = {}
        self._last_turn_dir: str | None = None
        self._pending_turn_dir: str | None = None
        self._pending_turn_count: int = 0
        self._distance_stop_confirms_by_cls: dict[str, int] = {}
        self._visual_close_confirms_by_cls: dict[str, int] = {}
        self._forward_gate_frames_by_key: dict[str, int] = {}
        self._last_wall_cm: float | None = None
        self._last_wall_age_frames: int = 0
        self._wall_unknown_forward_steps: int = 0
        self._gong_centered_frames: int = 0
        # Image-based anti-scrape guard state (see gong_view_guard_*).
        self._gong_slim_aspect_frames: int = 0
        self._gong_edge_hug_frames: int = 0
        self._gong_edge_hug_gap: int = 0
        self._gong_edge_hug_side: str | None = None
        self._gong_view_guard_actions: int = 0
        # cls -> (direction, last |offset| px, non-improving same-direction
        # turn streak); see align_stale_hold_after.
        self._align_watch: dict[str, tuple[str, float, int]] = {}
        self._blind_orbit_streak: int = 0
        self._gong_commits_done: int = 0
        self._pillar_centered_frames: int = 0
        # Wall escape maneuver bookkeeping: blind backward spent since the
        # last fresh wall observation, pending calibrated drive-out after a
        # turn-out, and commanded rotation since the last fresh observation
        # (invalidates stale front-wall estimates after large turns).
        self._blind_backward_ms_since_wall_obs: int = 0
        self._wall_escape_drive_out_pending: bool = False
        self._stale_wall_turn_deg: float = 0.0
        # Coarse pose guard state: heading (math convention, ccw positive)
        # in the start frame, robot-minus-pillar vector in cm, and a growing
        # uncertainty that anchors reset and dead reckoning inflates.
        self._pose_heading_deg: float = 0.0
        self._pose_rel_cm: tuple[float, float] | None = None
        self._pose_unc_cm: float = float("inf")

    def search_step(self, direction: str = "left", distance: DistanceObservation | None = None) -> MotionDecision:
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(wall_cm, "wall safety/soft escape backward during search")
        if direction == "left":
            self._note_turn_rotation_deg(self._timed_turn_deg(self.config.search_step_ms))
            self._pose_note_rotation_cw(-self._timed_turn_deg(self.config.search_step_ms))
            record = self.robot.turn_left(self.config.search_step_ms)
            self._last_turn_dir = "left"
            return self._decision(MotionAction.SEARCH, "searching left", record)
        if direction == "right":
            self._note_turn_rotation_deg(self._timed_turn_deg(self.config.search_step_ms))
            self._pose_note_rotation_cw(self._timed_turn_deg(self.config.search_step_ms))
            record = self.robot.turn_right(self.config.search_step_ms)
            self._last_turn_dir = "right"
            return self._decision(MotionAction.SEARCH, "searching right", record)
        raise ValueError("search direction must be 'left' or 'right'")

    def qr_mismatch_search_step(
        self,
        direction: str = "left",
        distance: DistanceObservation | None = None,
    ) -> MotionDecision:
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(wall_cm, "wall safety/soft escape backward during qr mismatch search")
        step_ms = max(50, min(1000, int(self.config.qr_mismatch_search_step_ms)))
        if direction == "left":
            self._note_turn_rotation_deg(self._timed_turn_deg(step_ms))
            self._pose_note_rotation_cw(-self._timed_turn_deg(step_ms))
            record = self.robot.turn_left(step_ms)
            self._last_turn_dir = "left"
            return self._decision(MotionAction.SEARCH, "qr mismatch searching left", record)
        if direction == "right":
            self._note_turn_rotation_deg(self._timed_turn_deg(step_ms))
            self._pose_note_rotation_cw(self._timed_turn_deg(step_ms))
            record = self.robot.turn_right(step_ms)
            self._last_turn_dir = "right"
            return self._decision(MotionAction.SEARCH, "qr mismatch searching right", record)
        raise ValueError("search direction must be 'left' or 'right'")

    def align_to_center(self, target: Detection) -> MotionDecision:
        offset = self._offset(target)
        if abs(offset) <= self.config.center_deadband_px:
            record = self.robot.stop()
            return self._decision(MotionAction.LOCKED, "target centered", record, target, offset)
        return self._turn_toward(target, offset)

    def approach_until_area(
        self,
        target: Detection,
        stop_area: float | None = None,
        distance: DistanceObservation | None = None,
        stop_distance_cm: float | None = None,
        forward_gate_key: str | None = None,
        forward_gate_frames_required: int = 1,
        forward_steer: bool = False,
        adaptive_forward: bool = True,
        forward_step_override_ms: int | None = None,
        stop_area_ratio: float | None = None,
    ) -> MotionDecision:
        if target.conf < self.config.min_conf:
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(MotionAction.ERROR, "target confidence below threshold", record, target, self._offset(target))

        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            return self._wall_escape_decision(
                wall_cm,
                "wall safety/soft escape backward",
                target=target,
                # Gongs/QRs are wall-mounted: a wall trip while facing one
                # means the tail points at the field interior. Pillars sit
                # at field center, so a pillar approach may have a wall at
                # its back and keeps the budgeted escape.
                rear_clear=target.cls in {"gong", "qrcode"},
            )

        if target.cls == "pillar":
            self._pose_anchor_from_pillar(target)
        visual_pillar_cm = self._visual_pillar_cm(target)
        trusted_pillar_cm = self._trusted_pillar_cm(distance, target)
        pillar_cm = visual_pillar_cm if visual_pillar_cm is not None else trusted_pillar_cm
        threshold_cm = stop_distance_cm if stop_distance_cm is not None else self.config.pillar_stop_distance_cm
        if target.cls in {"pillar", "label"}:
            stop_reason = self._pillar_like_stop_reason(
                target,
                pillar_cm,
                threshold_cm,
                suppress_visual_close=visual_pillar_cm is not None,
            )
            if stop_reason is not None:
                self._reset_forward_progress(target.cls)
                self._reset_forward_gate(forward_gate_key)
                record = self.robot.stop()
                return self._decision(MotionAction.STOP, stop_reason, record, target, self._offset(target))

        threshold = stop_area if stop_area is not None else self._default_stop_area(target.cls)
        effective_threshold = self._effective_stop_area(threshold, target, stop_area_ratio=stop_area_ratio)
        offset = self._offset(target)

        if target.cls == "gong" and self.config.gong_commit_enabled:
            return self._gong_align_commit(
                target,
                effective_threshold,
                wall_cm,
                forward_gate_key=forward_gate_key,
            )

        if target.cls == "pillar" and self.config.pillar_commit_enabled:
            return self._pillar_align_commit(
                target,
                effective_threshold,
                wall_cm,
                pillar_cm,
                threshold_cm,
                forward_gate_key=forward_gate_key,
            )

        distance_authoritative = target.cls in {"pillar", "label"} and pillar_cm is not None
        center_deadband_px = self._approach_center_deadband_px(target)
        if abs(offset) > center_deadband_px:
            allow_forward_steer = forward_steer and (
                target.cls not in {"pillar", "label"}
                or distance_authoritative
                or self.config.allow_pillar_forward_steer_without_distance
            )
            steer = (
                self._forward_steer_action(
                    target,
                    offset,
                    effective_threshold,
                    wall_cm=wall_cm,
                    ignore_stop_area=distance_authoritative,
                    forward_step_override_ms=forward_step_override_ms,
                )
                if allow_forward_steer
                else None
            )
            if steer is not None:
                self._reset_forward_progress(target.cls)
                self._reset_forward_gate(forward_gate_key)
                return steer
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            return self._turn_toward(target, offset)

        if not distance_authoritative and target.area >= effective_threshold:
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(MotionAction.STOP, "target reached stop area", record, target, self._offset(target))

        if not self._forward_gate_allows(forward_gate_key, forward_gate_frames_required):
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                "forward gate waiting for stable centered target",
                record,
                target,
                self._offset(target),
            )

        if self._forward_progress_blocked(target):
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(
                MotionAction.ERROR,
                "forward progress did not increase target area",
                record,
                target,
                self._offset(target),
            )

        ms = self._forward_step_ms(
            target,
            wall_cm,
            adaptive=adaptive_forward,
            base_override_ms=forward_step_override_ms,
        )
        record = self._move_forward(ms, wall_cm)
        return self._decision(MotionAction.FORWARD, "target centered but too far", record, target, self._offset(target))

    def _gong_align_commit(
        self,
        target: Detection,
        stop_area_threshold: float,
        wall_cm: float | None,
        forward_gate_key: str | None = None,
    ) -> MotionDecision:
        """Align with pure rotation, then commit a calibrated straight drive.

        No visual steering is mixed into forward motion: the two motions the
        chassis is actually calibrated for are timed rotation (cw/cc) and the
        calibrated straight profile. Everything else slipped on the real
        floor (see docs/gong_twitch evidence).
        """
        offset = self._offset(target)
        boundary_escape = self._gong_boundary_escape(target, wall_cm)
        if boundary_escape is not None:
            return boundary_escape

        view_guard = self._gong_view_guard(target, stop_area_threshold, offset)
        if view_guard is not None:
            return view_guard

        deadband = self._gong_align_deadband_px(target)
        if abs(offset) > deadband:
            self._gong_centered_frames = 0
            return self._turn_toward(target, offset)
        self._reset_alignment_watch(target.cls)

        if target.area >= stop_area_threshold:
            self._reset_gong_commit_progress()
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(MotionAction.STOP, "target reached stop area", record, target, offset)

        self._gong_centered_frames += 1
        required = (
            max(1, int(self.config.gong_align_confirm_frames))
            if self._gong_commits_done == 0
            else max(1, int(self.config.gong_recommit_confirm_frames))
        )
        if self._gong_centered_frames < required:
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                f"gong commit gate: confirming centered frames ({self._gong_centered_frames}/{required})",
                record,
                target,
                offset,
            )

        if self._forward_progress_blocked(target):
            self._reset_gong_commit_progress()
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(
                MotionAction.ERROR,
                "forward progress did not increase target area",
                record,
                target,
                offset,
            )

        ms, tier = self._gong_commit_ms(target, wall_cm)
        self._gong_centered_frames = 0
        self._gong_commits_done += 1
        record = self._move_forward(ms, wall_cm)
        return self._decision(
            MotionAction.FORWARD,
            f"gong commit straight forward ({tier}, {ms}ms)",
            record,
            target,
            offset,
        )

    # --- Wall escape maneuver (expert fix 2026-07-06) ----------------------

    def _wall_escape_pending(self, wall_cm: float | None) -> bool:
        """True when this step must be spent on wall escape: either a wall
        trip fired, or a turn-out from the previous step still owes its
        calibrated drive-out leg."""
        if self._wall_safety_tripped(wall_cm) or self._wall_soft_escape_tripped(wall_cm):
            return True
        return self.config.wall_escape_turn_out_enabled and self._wall_escape_drive_out_pending

    def _wall_escape_decision(
        self,
        wall_cm: float | None,
        legacy_reason: str,
        target: Detection | None = None,
        backward_ms: int | None = None,
        rear_clear: bool = False,
    ) -> MotionDecision:
        """One bounded wall-escape step.

        Legacy mode (turn-out disabled): a single timed backward, exactly as
        before, with the caller's reason string.

        Turn-out mode: backward steps are limited by a blind budget because
        the wall estimate is front-facing only and `bw` drives toward an
        unmeasured rear wall. Once the budget is spent the escape becomes
        turn out ~90 deg -> one calibrated straight drive, i.e. the robot
        leaves along a heading the camera can actually observe.

        `rear_clear=True` is for guards that only trip while FACING a
        measured near wall (gong boundary guard, qr view guard: the robot is
        squared up on a wall-mounted gong/QR). There the tail points at the
        field interior (~250 - 45 - 60 cm of clearance), so the backward is
        geometrically safe: it stays unclamped and never escalates to a
        turn-out that would throw away the frontal viewpoint. The motion is
        still accounted against the net-rearward counter.
        """
        offset = self._offset(target) if target is not None else None
        step_ms = max(50, int(backward_ms if backward_ms is not None else self.config.wall_escape_step_ms))

        if not self.config.wall_escape_turn_out_enabled:
            record = self.robot.move_backward(step_ms)
            self._note_backward_motion(step_ms)
            return self._decision(MotionAction.BACKWARD, legacy_reason, record, target, offset)

        tripped = self._wall_safety_tripped(wall_cm) or self._wall_soft_escape_tripped(wall_cm)
        if self._wall_escape_drive_out_pending and not tripped:
            # Heading was rotated ~90 deg away from the offending wall on the
            # previous escape step; leave with one calibrated straight drive
            # (parallel to the old wall face) instead of another blind bw.
            # The rearward-displacement counter no longer describes any
            # single direction after the rotation, so it restarts here.
            self._wall_escape_drive_out_pending = False
            self._blind_backward_ms_since_wall_obs = 0
            drive_ms = max(100, int(self.config.wall_escape_turn_out_forward_ms))
            record = self._move_forward(drive_ms, wall_cm)
            return self._decision(
                MotionAction.FORWARD,
                f"wall escape: calibrated drive out ({drive_ms}ms) after turn-out",
                record,
                target,
                offset,
            )

        budget = max(0, int(self.config.wall_escape_blind_backward_budget_ms))
        if rear_clear:
            self._wall_escape_drive_out_pending = False
            record = self.robot.move_backward(step_ms)
            self._note_backward_motion(step_ms)
            return self._decision(
                MotionAction.BACKWARD,
                f"{legacy_reason} (rear toward field interior)",
                record,
                target,
                offset,
            )
        remaining = budget - self._blind_backward_ms_since_wall_obs
        if remaining >= step_ms:
            self._wall_escape_drive_out_pending = False
            record = self.robot.move_backward(step_ms)
            self._note_backward_motion(step_ms)
            return self._decision(
                MotionAction.BACKWARD,
                f"{legacy_reason} (blind backward budget {self._blind_backward_ms_since_wall_obs}/{budget}ms)",
                record,
                target,
                offset,
            )

        # Blind budget exhausted: rotate out of the wall face instead of
        # backing further toward an unmeasured rear wall. The stale
        # front-wall estimate belongs to the old heading and is dropped.
        turn_dir = self._wall_escape_turn_direction(target)
        turn_ms = max(100, int(self.config.wall_escape_turn_out_ms))
        self._note_turn_rotation_deg(self._timed_turn_deg(turn_ms))
        self._pose_note_rotation_cw(self._timed_turn_deg(turn_ms) * (1.0 if turn_dir == "right" else -1.0))
        self._last_wall_cm = None
        self._wall_escape_drive_out_pending = True
        self._last_turn_dir = turn_dir
        if turn_dir == "left":
            record = self.robot.turn_left(turn_ms)
            action = MotionAction.TURN_LEFT
        else:
            record = self.robot.turn_right(turn_ms)
            action = MotionAction.TURN_RIGHT
        return self._decision(
            action,
            f"wall escape: turn out {turn_dir} from wall before calibrated drive",
            record,
            target,
            offset,
        )

    def _wall_escape_turn_direction(self, target: Detection | None) -> str:
        """Turn AWAY from the target side so the escape rotation does not
        sweep the nose across the target's wall face; with no target, break
        the tie by alternating with the last commanded turn direction."""
        if target is not None:
            offset = self._offset(target)
            if abs(offset) > 1.0:
                return "right" if offset < 0 else "left"
        return "right" if self._last_turn_dir == "left" else "left"

    def blind_lateral_probe(
        self,
        *,
        clockwise: bool,
        distance: DistanceObservation | None = None,
        reason: str = "lateral probe",
    ) -> MotionDecision:
        """Short bounded lateral probe when QR view recovery loses target.

        Rotation alone cannot reduce steep QR incidence; this moves the
        camera along the wall while still checking the front-wall guard.
        """
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(
                wall_cm,
                "wall safety/soft escape backward during lateral probe",
                rear_clear=True,
            )
        speed = max(8, int(self.config.qr_view_speed))
        turn = max(0, int(self.config.qr_view_turn))
        step_ms = max(100, int(self.config.qr_view_step_ms) * 3)
        if clockwise:
            self._pose_note_generic_mv(self._strafe_angle("left"), speed, turn, step_ms)
            record = self.robot.move_control(self._strafe_angle("left"), speed, turn, step_ms)
        else:
            self._pose_note_generic_mv(self._strafe_angle("right"), speed, -turn, step_ms)
            record = self.robot.move_control(self._strafe_angle("right"), speed, -turn, step_ms)
        return self._decision(MotionAction.ORBIT, reason, record)

    def sibling_strafe_step(
        self,
        direction: str,
        distance: DistanceObservation | None = None,
        reason: str = "sibling reposition strafe",
    ) -> MotionDecision:
        """Pure lateral step (turn=0) toward `direction` while still facing
        the gong wall.

        Used after a same-wall sibling switch: translating ALONG the wall
        keeps the camera frontal to the sibling's QR code, whereas the old
        turn-and-approach from QR-scan range ran almost parallel to the wall,
        clipped it, and ended at an incidence angle that in-place rotation
        could never recover. The front-wall guard still applies: a pending
        wall escape preempts the strafe.
        """
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(
                wall_cm,
                "wall safety/soft escape backward during sibling strafe",
                rear_clear=True,
            )
        speed = max(8, min(100, int(self.config.sibling_strafe_speed)))
        step_ms = max(100, int(self.config.sibling_strafe_step_ms))
        angle = self._strafe_angle(direction)
        self._pose_note_generic_mv(angle, speed, 0, step_ms)
        record = self.robot.move_control(angle, speed, 0, step_ms)
        return self._decision(MotionAction.ORBIT, reason, record)

    def bounded_backward(self, ms: int, *, guaranteed_clear: bool = False) -> CommandRecord:
        """Timed backward with the blind-backward budget applied.

        Used by the state machine for its own backoffs (e.g. the QR-mismatch
        bw550). Backward motion is blind, so with the turn-out escape enabled
        the requested duration is clamped to the remaining budget; when
        nothing meaningful is left an `st` is sent instead -- the caller's
        follow-up turn/reposition still relocates the robot without driving
        toward an unmeasured rear wall."""
        requested = max(50, int(ms))
        if guaranteed_clear or not self.config.wall_escape_turn_out_enabled:
            # guaranteed_clear: the robot is nose-close to the gong wall
            # (frame-filling gong/QR or a just-executed attack), so the rear
            # clearance is geometrically guaranteed by the 250 cm field;
            # account the motion but do not clamp it.
            record = self.robot.move_backward(requested)
            self._note_backward_motion(requested)
            return record
        budget = max(0, int(self.config.wall_escape_blind_backward_budget_ms))
        remaining = max(0, budget - self._blind_backward_ms_since_wall_obs)
        allowed = min(requested, remaining)
        if allowed < 100:
            return self.robot.stop()
        record = self.robot.move_backward(allowed)
        self._note_backward_motion(allowed)
        return record

    def note_external_rotation(self, deg: float, clockwise: bool = True) -> None:
        """Hook for rotations the state machine issues directly (s90/n90),
        so the stale-wall and pose bookkeeping stay accurate."""
        self._note_turn_rotation_deg(deg)
        self._pose_note_rotation_cw(abs(float(deg)) * (1.0 if clockwise else -1.0))

    def _note_turn_rotation_deg(self, deg: float) -> None:
        self._stale_wall_turn_deg += abs(float(deg))

    def _timed_turn_deg(self, ms: int) -> float:
        ninety_ms = max(1, int(self.config.ninety_turn_equivalent_ms))
        return abs(int(ms)) * (90.0 / float(ninety_ms))

    def _stale_wall_rotation_exceeded(self) -> bool:
        limit = float(self.config.wall_stale_max_turn_deg)
        return limit > 0.0 and self._stale_wall_turn_deg > limit

    # --- Coarse pose guard (expert fix 2026-07-06, round 4) ----------------

    def _pose_note_rotation_cw(self, deg_cw: float) -> None:
        if not self.config.pose_guard_enabled:
            return
        # Math convention: ccw positive; a clockwise command decreases it.
        self._pose_heading_deg -= float(deg_cw)
        self._pose_unc_cm += 0.02 * abs(float(deg_cw))

    def _pose_note_translation(self, body_angle_deg: float, distance_cm: float, drift: float = 0.15) -> None:
        if not self.config.pose_guard_enabled or self._pose_rel_cm is None:
            return
        import math

        ang = math.radians(self._pose_heading_deg + float(body_angle_deg))
        dx = float(distance_cm) * math.cos(ang)
        dy = float(distance_cm) * math.sin(ang)
        px, py = self._pose_rel_cm
        self._pose_rel_cm = (px + dx, py + dy)
        self._pose_unc_cm += max(0.0, drift) * abs(float(distance_cm))

    def _pose_note_orbit_arc(self, clockwise_family: bool, step_ms: int) -> None:
        """Dead reckon the calibrated orbit family as a pillar-centered arc.

        The latest board measurements showed this command family keeps roughly
        the same pillar radius while changing the viewing angle, so the coarse
        pose guard should preserve the robot-to-pillar distance instead of
        using the older ahead-pivot approximation.
        """
        if not self.config.pose_guard_enabled or self._pose_rel_cm is None:
            return
        import math

        sweep = float(self.config.orbit_full_step_deg) * (max(0, int(step_ms)) / max(1.0, float(self.config.orbit_step_ms)))
        phi = math.radians(sweep) * (-1.0 if clockwise_family else 1.0)
        px, py = self._pose_rel_cm
        cos_p, sin_p = math.cos(phi), math.sin(phi)
        self._pose_rel_cm = (
            px * cos_p - py * sin_p,
            px * sin_p + py * cos_p,
        )
        self._pose_heading_deg += math.degrees(phi)
        self._pose_unc_cm += 0.08 * abs(sweep)

    def _pose_note_generic_mv(self, angle_deg: int, speed: int, turn: int, ms: int) -> None:
        """Uncalibrated mv (strafe arcs, turn-corrected orbit steps outside
        the calibrated family): rough translation + turn integration with a
        generous drift term."""
        if not self.config.pose_guard_enabled or self._pose_rel_cm is None:
            return
        rate_cm_s = (float(self.config.calibrated_forward_mm_per_s) / 10.0) * (
            max(0, int(speed)) / max(1.0, float(self.config.calibrated_forward_reference_speed))
        )
        distance_cm = rate_cm_s * (max(0, int(ms)) / 1000.0)
        self._pose_note_translation(float(angle_deg), distance_cm, drift=0.35)
        # Positive turn is clockwise on this chassis; magnitude uncalibrated.
        self._pose_note_rotation_cw((float(turn) / 1000.0) * 210.0 * (max(0, int(ms)) / 1000.0))

    def _pose_note_orbit_step(self, angle: int, speed: int, turn: int, ms: int) -> None:
        """Classify exactly like the simulator/board: the calibrated orbit
        family is an ideal pivot rotation; anything else integrates through
        the generic mv model with generous drift."""
        clockwise_family = 230 <= int(angle) % 360 <= 300
        counter_family = 60 <= int(angle) % 360 <= 130
        if (clockwise_family or counter_family) and 20 <= int(speed) <= 30:
            self._pose_note_orbit_arc(clockwise_family, ms)
            return
        self._pose_note_generic_mv(int(angle), int(speed), int(turn), int(ms))

    def _pose_anchor_from_pillar(self, pillar: Detection) -> None:
        """Anchor r from the pillar bbox height and the calibrated focal
        length. Needs no distance model, so it works in every distance-
        dropout stress mode as long as YOLO reports the pillar unclipped."""
        cfg = self.config
        focal = float(cfg.pose_guard_focal_px) or float(cfg.camera_focal_length_px)
        if not cfg.pose_guard_enabled or focal <= 0:
            return
        if pillar.conf < max(0.05, float(cfg.pose_guard_anchor_min_conf)):
            return
        import math

        frame_h = max(1.0, float(pillar.frame_h))
        frame_w = max(1.0, float(pillar.frame_w))
        height_ok = pillar.y1 > 2.0 and pillar.y2 < frame_h - 2.0 and float(pillar.height) >= 24.0
        width_ok = pillar.x1 > 2.0 and pillar.x2 < frame_w - 2.0 and float(pillar.width) >= 16.0
        if height_ok:
            range_face_cm = (focal * float(cfg.pose_guard_pillar_height_mm) / max(1.0, float(pillar.height))) / 10.0
            unc_base, unc_slope = 5.0, 0.05
        elif width_ok:
            # Close range: the 37 cm pillar clips the frame vertically long
            # before the 18 cm width clips it horizontally.
            range_face_cm = (focal * float(cfg.pose_guard_pillar_width_mm) / max(1.0, float(pillar.width))) / 10.0
            unc_base, unc_slope = 8.0, 0.10
        else:
            return
        r_center = range_face_cm + float(cfg.pose_guard_range_offset_cm)
        # Pixel offset > 0 means the pillar is right of center, i.e. at a
        # smaller math bearing than the heading.
        bearing = math.radians(
            self._pose_heading_deg - self._offset(pillar) / max(1.0, float(cfg.pose_guard_pixels_per_degree))
        )
        self._pose_rel_cm = (-r_center * math.cos(bearing), -r_center * math.sin(bearing))
        self._pose_unc_cm = unc_base + unc_slope * r_center

    def _pose_margin_slow(self) -> bool:
        margin = self._pose_wall_margin_cm()
        return margin is not None and margin <= float(self.config.pose_guard_slow_margin_cm)

    def _pose_margin_stop(self) -> bool:
        margin = self._pose_wall_margin_cm()
        return margin is not None and margin <= float(self.config.pose_guard_stop_margin_cm)

    def _pose_wall_margin_cm(self) -> float | None:
        cfg = self.config
        if not cfg.pose_guard_enabled or self._pose_rel_cm is None:
            return None
        if self._pose_unc_cm > max(1.0, float(cfg.pose_guard_max_uncertainty_cm)):
            return None
        px, py = self._pose_rel_cm
        r = (px * px + py * py) ** 0.5
        return float(cfg.pose_guard_field_half_cm) - r - self._pose_unc_cm - float(cfg.pose_guard_robot_radius_cm)

    def _reset_gong_view_guard(self) -> None:
        """Full reset: target lost / new episode. Also releases the action
        budget."""
        self._reset_gong_view_guard_signals()
        self._gong_edge_hug_side = None
        self._gong_view_guard_actions = 0

    def _reset_gong_view_guard_signals(self) -> None:
        """Signal-only reset: forces re-confirmation before the next guard
        action but keeps the bounded action budget (which must only refresh
        on a genuine new episode, never on stop-area flicker)."""
        self._gong_slim_aspect_frames = 0
        self._gong_edge_hug_frames = 0
        self._gong_edge_hug_gap = 0

    def _gong_view_guard(
        self,
        target: Detection,
        stop_area_threshold: float,
        offset: float,
    ) -> MotionDecision | None:
        """Image-only anti-wall-scrape guard for the gong approach.

        Never consults the front-wall distance estimate (it flip-flops
        frame to frame and over-reads under oblique headings). Two signals
        from the detection bbox itself:

        1. Edge hug: the gong persistently sits near the SAME frame edge
           while being approached. Turning re-centers the image but leaves
           the chassis on a wall-tangent line, so the next forward commit
           scrapes the wall. Recovery = one pure strafe AWAY from the
           hugged edge (opens standoff from that wall while keeping
           heading); the gong drifts further toward the edge, the normal
           align turn then rotates toward it, and the pair of motions walks
           the chassis onto the gong's frontal normal.
        2. Slim aspect: the round gong plate reads width/height well below
           1.0 only under an oblique incidence (~acos(aspect)). Forward
           commits are blocked; if a hug side is known the same strafe-away
           recovery runs, otherwise one budgeted backward opens the range so
           the approach can re-square from a more forgiving geometry.

        All actions are bounded by gong_view_guard_max_actions; when the
        budget is spent the guard falls through (never dead-locks the
        approach) but forward commits stay blocked only while the signals
        persist, so the worst case degrades to the old behavior.
        """
        cfg = self.config
        if not bool(cfg.gong_view_guard_enabled):
            return None
        if target.area >= stop_area_threshold:
            # Attack range already reached: let the stop/attack path run.
            # Signals re-confirm from scratch, but the action budget is NOT
            # refreshed - area flicker around the stop threshold must not
            # hand the guard an unlimited budget.
            self._reset_gong_view_guard_signals()
            return None
        frame_area = max(1.0, float(target.frame_w) * float(target.frame_h))
        if (target.area / frame_area) < max(0.0, float(cfg.gong_view_guard_min_area_ratio)):
            # Far away the bbox is a handful of pixels: aspect/edge signals
            # are noise and the wall risk is nil. Keep counters cold.
            self._gong_slim_aspect_frames = 0
            self._gong_edge_hug_frames = 0
            return None

        # --- update signals -------------------------------------------------
        aspect = target.width / max(1.0, target.height)
        if aspect <= max(0.05, float(cfg.gong_view_min_aspect_ratio)):
            self._gong_slim_aspect_frames += 1
        else:
            self._gong_slim_aspect_frames = 0

        frame_w = max(1.0, float(target.frame_w))
        margin = max(8.0, frame_w * max(0.005, float(cfg.gong_edge_hug_margin_ratio)))
        hug_side: str | None = None
        if target.x1 <= margin and offset < 0:
            hug_side = "left"
        elif target.x2 >= frame_w - margin and offset > 0:
            hug_side = "right"
        if hug_side is not None:
            if hug_side == self._gong_edge_hug_side:
                self._gong_edge_hug_frames += 1
            else:
                self._gong_edge_hug_side = hug_side
                self._gong_edge_hug_frames = 1
            self._gong_edge_hug_gap = 0
        else:
            # The scrape spiral re-centers the gong between hug frames
            # (turn -> center -> forward -> hug again). Tolerate short gaps;
            # only a sustained non-hug run clears the event count.
            self._gong_edge_hug_gap += 1
            if self._gong_edge_hug_gap > max(0, int(cfg.gong_edge_hug_reset_gap_frames)):
                self._gong_edge_hug_frames = 0

        hug_confirmed = self._gong_edge_hug_frames >= max(1, int(cfg.gong_edge_hug_confirm_frames))
        slim_confirmed = self._gong_slim_aspect_frames >= max(1, int(cfg.gong_view_aspect_confirm_frames))
        if not hug_confirmed and not slim_confirmed:
            return None

        self._reset_gong_commit_progress()
        self._reset_forward_progress(target.cls)
        if self._gong_view_guard_actions >= max(1, int(cfg.gong_view_guard_max_actions)):
            # Budget spent: do not act, but hold this frame instead of
            # letting a forward commit through while the signal persists.
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                "gong view guard: action budget spent, hold (no forward while oblique)",
                record,
                target,
                offset,
            )
        self._gong_view_guard_actions += 1

        strafe_side: str | None = None
        if hug_confirmed and self._gong_edge_hug_side in {"left", "right"}:
            strafe_side = "right" if self._gong_edge_hug_side == "left" else "left"
            trigger = f"edge hug {self._gong_edge_hug_side} x{self._gong_edge_hug_frames}"
        elif slim_confirmed and self._gong_edge_hug_side in {"left", "right"}:
            strafe_side = "right" if self._gong_edge_hug_side == "left" else "left"
            trigger = f"slim aspect {aspect:.2f} with last hug {self._gong_edge_hug_side}"
        else:
            trigger = f"slim aspect {aspect:.2f}"

        if strafe_side is not None:
            self._reset_gong_view_guard_signals()
            speed = max(8, min(100, int(cfg.gong_view_guard_strafe_speed)))
            step_ms = max(100, int(cfg.gong_view_guard_strafe_ms))
            angle = self._strafe_angle(strafe_side)
            self._pose_note_generic_mv(angle, speed, 0, step_ms)
            record = self.robot.move_control(angle, speed, 0, step_ms)
            return self._decision(
                MotionAction.ORBIT,
                f"gong view guard: {trigger}, strafe {strafe_side} off the wall tangent",
                record,
                target,
                offset,
            )

        self._reset_gong_view_guard_signals()
        step_ms = max(100, int(cfg.gong_view_guard_backoff_ms))
        record = self.bounded_backward(step_ms)
        return self._decision(
            MotionAction.BACKWARD,
            f"gong view guard: {trigger}, open range before re-squaring",
            record,
            target,
            offset,
        )

    def _gong_boundary_escape(self, target: Detection, wall_cm: float | None) -> MotionDecision | None:
        if wall_cm is None or not self.config.wall_soft_limit_enabled:
            return None
        boundary_cm = max(
            float(self.config.wall_soft_escape_distance_cm),
            float(self.config.qr_view_wall_escape_distance_cm),
            min(float(self.config.wall_soft_slow_distance_cm), 45.0),
        )
        if wall_cm > boundary_cm:
            return None

        frame_w = max(1.0, float(target.frame_w))
        edge_margin = max(30.0, frame_w * 0.06)
        offset = self._offset(target)
        near_edge = target.x1 <= edge_margin or target.x2 >= frame_w - edge_margin
        far_off_center = abs(offset) >= max(self._gong_align_deadband_px(target) * 1.5, frame_w * 0.28)
        if not near_edge and not far_off_center:
            return None

        self._reset_gong_commit_progress()
        self._reset_forward_progress(target.cls)
        step_ms = max(
            300,
            int(self.config.wall_escape_step_ms),
            int(self.config.qr_too_close_backoff_ms),
        )
        return self._wall_escape_decision(
            wall_cm,
            "gong boundary guard: back off before edge alignment",
            target=target,
            backward_ms=step_ms,
            rear_clear=True,
        )

    def _gong_align_deadband_px(self, target: Detection) -> float:
        deadband = float(self.config.gong_align_deadband_px)
        if deadband <= 0:
            deadband = self._approach_center_deadband_px(target)
        return max(8.0, deadband)

    def _pillar_align_commit(
        self,
        target: Detection,
        stop_area_threshold: float,
        wall_cm: float | None,
        pillar_cm: float | None,
        stop_distance_cm: float,
        forward_gate_key: str | None = None,
    ) -> MotionDecision:
        offset = self._offset(target)
        deadband = self._pillar_align_deadband_px(target)
        if abs(offset) > deadband:
            self._reset_pillar_commit_progress()
            return self._turn_toward(target, offset)

        if pillar_cm is None and target.area >= stop_area_threshold:
            self._reset_pillar_commit_progress()
            self._reset_forward_progress(target.cls)
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(MotionAction.STOP, "target reached stop area", record, target, offset)

        if pillar_cm is not None and pillar_cm <= stop_distance_cm:
            self._reset_pillar_commit_progress()
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                "pillar commit gate: distance at stop threshold, wait for confirmation",
                record,
                target,
                offset,
            )

        self._pillar_centered_frames += 1
        required = max(1, int(self.config.pillar_align_confirm_frames))
        if self._pillar_centered_frames < required:
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                f"pillar commit gate: confirming centered frames ({self._pillar_centered_frames}/{required})",
                record,
                target,
                offset,
            )

        if self._forward_progress_blocked(target):
            self._reset_pillar_commit_progress()
            self._reset_forward_gate(forward_gate_key)
            record = self.robot.stop()
            return self._decision(
                MotionAction.ERROR,
                "forward progress did not increase target area",
                record,
                target,
                offset,
            )

        ms, tier = self._pillar_commit_ms(target, pillar_cm, stop_distance_cm, wall_cm)
        if ms <= 0:
            self._reset_pillar_commit_progress()
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                "pillar commit gate: too close for another straight commit",
                record,
                target,
                offset,
            )

        self._pillar_centered_frames = 0
        record = self._move_forward(ms, wall_cm)
        return self._decision(
            MotionAction.FORWARD,
            f"pillar commit straight forward ({tier}, {ms}ms)",
            record,
            target,
            offset,
        )

    def _pillar_align_deadband_px(self, target: Detection) -> float:
        deadband = float(self.config.pillar_align_deadband_px)
        if deadband <= 0:
            deadband = self._approach_center_deadband_px(target)
        return max(8.0, deadband)

    def _pillar_commit_ms(
        self,
        target: Detection,
        pillar_cm: float | None,
        stop_distance_cm: float,
        wall_cm: float | None,
    ) -> tuple[int, str]:
        if pillar_cm is not None:
            gap_cm = float(pillar_cm) - float(stop_distance_cm)
            if gap_cm <= 0.0:
                return 0, "at-stop"
            if pillar_cm >= float(self.config.pillar_commit_far_distance_cm):
                cap_ms, tier = int(self.config.pillar_commit_far_ms), "far"
            elif pillar_cm >= float(self.config.pillar_commit_near_distance_cm):
                cap_ms, tier = int(self.config.pillar_commit_mid_ms), "mid"
            else:
                cap_ms, tier = int(self.config.pillar_commit_near_ms), "near"

            speed_mm_s = max(1.0, float(self.config.calibrated_forward_mm_per_s))
            margin_cm = max(0.0, float(self.config.pillar_commit_distance_margin_cm))
            travel_cm = max(0.0, gap_cm - margin_cm)
            distance_ms = int(round((travel_cm * 10.0 / speed_mm_s) * 1000.0))
            if distance_ms <= 0:
                distance_ms = 120
            ms = min(max(100, cap_ms), max(100, distance_ms))
        else:
            height_ratio = target.height / max(1.0, float(target.frame_h))
            if height_ratio < 0.42:
                ms, tier = int(self.config.pillar_commit_far_ms), "far/visual"
            elif height_ratio < 0.72:
                ms, tier = int(self.config.pillar_commit_mid_ms), "mid/visual"
            else:
                ms, tier = int(self.config.pillar_commit_near_ms), "near/visual"

        ms = max(100, int(ms))
        if self._wall_soft_slowed(wall_cm) or self._unknown_wall_forward_cap_active(wall_cm):
            ms = max(100, min(ms, int(self.config.wall_soft_forward_cap_ms)))
            tier = f"{tier}/wall-capped"
        return ms, tier

    def _gong_commit_ms(self, target: Detection, wall_cm: float | None) -> tuple[int, str]:
        frame_area = max(1.0, float(target.frame_w * target.frame_h))
        area_ratio = target.area / frame_area
        if area_ratio < max(0.005, float(self.config.gong_commit_far_area_ratio)):
            ms, tier = int(self.config.gong_commit_far_ms), "far"
        elif area_ratio < max(0.01, float(self.config.gong_commit_near_area_ratio)):
            ms, tier = int(self.config.gong_commit_mid_ms), "mid"
        else:
            ms, tier = int(self.config.gong_commit_near_ms), "near"
        ms = max(100, ms)
        if self._unknown_wall_forward_cap_active(wall_cm):
            ms = max(100, min(ms, int(self.config.wall_soft_forward_cap_ms)))
            tier = f"{tier}/wall-capped"
        else:
            capped_ms = self._gong_wall_clearance_capped_ms(ms, wall_cm)
            if capped_ms < ms:
                ms = capped_ms
                tier = f"{tier}/wall-clearance-capped"
        if self._pose_margin_slow():
            ms = max(100, min(ms, int(self.config.wall_soft_forward_cap_ms)))
            tier = f"{tier}/pose-capped"
        return ms, tier

    def _gong_wall_clearance_capped_ms(self, ms: int, wall_cm: float | None) -> int:
        if not self.config.wall_soft_limit_enabled or wall_cm is None:
            return int(ms)
        reserve_cm = max(
            float(self.config.wall_soft_escape_distance_cm),
            float(self.config.qr_view_wall_escape_distance_cm),
            min(float(self.config.wall_soft_slow_distance_cm), 45.0),
        )
        allowed_cm = float(wall_cm) - reserve_cm
        if allowed_cm <= 0.0:
            return min(int(ms), 100)
        travel_cm = self._estimated_forward_travel_cm(ms)
        if travel_cm <= allowed_cm:
            return int(ms)
        rate_cm_s = self._estimated_forward_travel_cm(1000)
        if rate_cm_s <= 0.0:
            return int(ms)
        return max(100, min(int(ms), int((allowed_cm / rate_cm_s) * 1000.0)))

    def _reset_gong_commit_progress(self) -> None:
        self._gong_centered_frames = 0

    def _reset_pillar_commit_progress(self) -> None:
        self._pillar_centered_frames = 0

    def note_gong_target_lost(self) -> None:
        self._reset_alignment_watch("gong")
        self._reset_alignment_watch("qrcode")
        """Called by the state machine when the gong target is lost so a
        reappearing target must re-confirm centering before any commit."""
        self._gong_centered_frames = 0
        self._reset_gong_view_guard()
        self._reset_forward_progress("gong")

    def commit_straight(
        self,
        ms: int,
        distance: DistanceObservation | None = None,
        reason: str = "calibrated straight commit",
        ignore_wall_soft: bool = False,
    ) -> MotionDecision:
        """One bounded, calibrated straight drive with no visual steering.

        `ignore_wall_soft=True` is for the QR-metric blind attack commit: the
        "wall" ahead at that moment IS the gong wall, the drive length is
        already standoff-derived and bounded, so the soft-escape must not
        replace the final commit with a backward step (which previously left
        `blind_commit_done` set and attacked from too far). The hard wall
        safety, when enabled, still applies."""
        wall_cm = self._wall_cm(distance)
        if ignore_wall_soft:
            if self._wall_safety_tripped(wall_cm):
                return self._wall_escape_decision(wall_cm, "wall safety backward before commit")
        elif self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(wall_cm, "wall safety/soft escape backward before commit")
        bounded_ms = max(50, min(30000, int(ms)))
        record = self._move_forward(bounded_ms, wall_cm)
        return self._decision(MotionAction.FORWARD, reason, record)

    def circle_search_label(
        self,
        pillar: Detection | None,
        label: Detection | None,
        clockwise: bool = True,
        distance: DistanceObservation | None = None,
        coarse: bool = False,
    ) -> MotionDecision:
        if label is not None and label.conf >= self.config.label_min_conf:
            record = self.robot.stop()
            return self._decision(MotionAction.LOCKED, "label detected", record, label, self._offset(label))

        if pillar is None:
            return self.blind_orbit_search(clockwise=clockwise, distance=distance, coarse=coarse)

        return self.orbit_around_pillar(pillar, clockwise=clockwise, distance=distance, coarse=coarse)

    def orbit_around_pillar(
        self,
        pillar: Detection,
        clockwise: bool = True,
        distance: DistanceObservation | None = None,
        coarse: bool = False,
        refine: bool = False,
        step_ms_override: int | None = None,
        allow_recenter: bool = True,
    ) -> MotionDecision:
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(wall_cm, "wall safety/soft escape backward during orbit", target=pillar)

        self._blind_orbit_streak = 0
        self._pose_anchor_from_pillar(pillar)
        zone = self._pillar_standoff_zone(pillar, distance)
        pose_margin = self._pose_wall_margin_cm()
        pose_capped = False
        if pose_margin is not None and pose_margin <= float(self.config.pose_guard_slow_margin_cm):
            # Geometric wall floor from the field-center distance bound: the
            # orbit ring has ballooned toward a wall. Pull the ring inward
            # regardless of what the standoff zone says, and shorten the arc.
            zone = "too_close"
            pose_capped = True
        ok_turn = max(20, min(1000, abs(int(self._orbit_turn_setting(refine=refine)))))
        too_close_turn = max(20, ok_turn - 15)
        too_far_turn = min(1000, ok_turn + 20)
        offset = self._offset(pillar)
        if allow_recenter and abs(offset) > self._orbit_recenter_deadband_px(pillar):
            decision = self._turn_toward(pillar, offset)
            return MotionDecision(
                action=decision.action,
                reason=f"recenter pillar before orbit ({zone})",
                command=decision.command,
                target_cls=decision.target_cls,
                offset_px=decision.offset_px,
                area=decision.area,
            )
        if clockwise:
            angle = self._orbit_angle_for_zone(clockwise=True, zone=zone)
            base_turn = {"too_close": too_close_turn, "ok": ok_turn, "too_far": too_far_turn}[zone]
            reason = f"orbit clockwise/left with pillar standoff {zone}"
        else:
            angle = self._orbit_angle_for_zone(clockwise=False, zone=zone)
            base_turn = {"too_close": -too_close_turn, "ok": -ok_turn, "too_far": -too_far_turn}[zone]
            reason = f"orbit counterclockwise/right with pillar standoff {zone}"

        turn = self._orbit_turn_value(pillar, base_turn) if allow_recenter else base_turn
        # NOTE: orbit arcs intentionally do NOT feed _note_turn_rotation_deg.
        # During an orbit the heading sweeps past the walls and periodically
        # samples genuinely low wall values; keeping those (stale) values
        # alive shortens the next arcs near the wall side of the ring
        # (_orbit_step_ms caps to wall_soft_forward_cap_ms), which is a
        # conservative and desirable effect. Rotation invalidation is for
        # in-place turns followed by forward drives, not for orbit arcs.
        orbit_ms = self._orbit_step_ms(wall_cm, coarse=coarse, refine=refine, override_ms=step_ms_override)
        if pose_capped:
            orbit_ms = max(50, min(orbit_ms, int(self.config.wall_soft_forward_cap_ms)))
            reason = f"{reason} [pose guard margin {pose_margin:.0f}cm: ring inward + short arc]"
        orbit_speed = self._orbit_speed(wall_cm, coarse=coarse, refine=refine)
        self._pose_note_orbit_step(angle, orbit_speed, turn, orbit_ms)
        record = self.robot.move_control(
            angle,
            orbit_speed,
            turn,
            orbit_ms,
        )
        return self._decision(MotionAction.ORBIT, reason, record, pillar, self._offset(pillar))

    def blind_orbit_search(
        self,
        clockwise: bool = True,
        distance: DistanceObservation | None = None,
        coarse: bool = False,
        refine: bool = False,
        step_ms_override: int | None = None,
    ) -> MotionDecision:
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(wall_cm, "wall safety/soft escape backward during blind orbit")

        angle = self._left_forward_orbit_angle() if clockwise else self._right_forward_orbit_angle()
        configured_turn = abs(int(self._orbit_turn_setting(refine=refine)))
        turn = configured_turn if clockwise else -configured_turn
        turn = max(-1000, min(1000, turn))
        step_ms = self._orbit_step_ms(wall_cm, coarse=coarse, refine=refine, override_ms=step_ms_override)
        # The geometric wall floor applies to EVERY blind arc, including the
        # state machine's short override continuations (which is exactly how
        # the focus_pulses run walked into the wall while the guard slept).
        pose_margin = self._pose_wall_margin_cm()
        pose_stop = pose_margin is not None and pose_margin <= float(self.config.pose_guard_stop_margin_cm)
        if pose_margin is not None and pose_margin <= float(self.config.pose_guard_slow_margin_cm):
            step_ms = max(50, min(step_ms, int(self.config.wall_soft_forward_cap_ms)))
        if step_ms_override is None:
            self._blind_orbit_streak += 1
            translation_limit = max(0, int(self.config.blind_orbit_max_translation_steps))
            if pose_stop or (translation_limit and self._blind_orbit_streak > translation_limit):
                # Bounded blind orbit: the arc chain has gone this long with
                # zero pillar sightings, so open-loop translation must stop
                # growing the ring radius (14/120 shipped sweeps reached the
                # sim's 16 cm wall-contact clamp inside such chains). Rotate
                # in place, in the orbit's yaw direction, until the pillar
                # is re-found; orbit_around_pillar resets the streak.
                spin_ms = max(50, min(int(self.config.search_step_ms), int(self.config.orbit_step_ms)))
                self._note_turn_rotation_deg(self._timed_turn_deg(spin_ms))
                spin_reason = (
                    f"blind orbit pose guard (margin {pose_margin:.0f}cm): rotate in place to re-find pillar"
                    if pose_stop
                    else "blind orbit bounded: rotate in place to re-find pillar"
                )
                if clockwise:
                    self._pose_note_rotation_cw(self._timed_turn_deg(spin_ms))
                    record = self.robot.turn_right(spin_ms)
                    self._last_turn_dir = "right"
                    return self._decision(MotionAction.SEARCH, spin_reason, record)
                self._pose_note_rotation_cw(-self._timed_turn_deg(spin_ms))
                record = self.robot.turn_left(spin_ms)
                self._last_turn_dir = "left"
                return self._decision(MotionAction.SEARCH, spin_reason, record)
            half_limit = max(1, int(self.config.blind_orbit_half_step_limit))
            if self._blind_orbit_streak <= half_limit:
                # Blind steps have no visual feedback; near a recent sighting
                # a full 45-degree open-loop step is how the orbit "drifts
                # even after calibration" and jumps the label window, so use
                # half-steps. Deep in a blind stretch, revert to full steps
                # for coverage (fixed half-cadence aliases with periodic
                # detection dropouts).
                scale = max(0.2, min(1.0, float(self.config.blind_orbit_step_scale)))
                step_ms = max(50, int(round(step_ms * scale)))
        if pose_stop and step_ms_override is not None:
            spin_ms = max(50, min(int(self.config.search_step_ms), int(self.config.orbit_step_ms)))
            self._note_turn_rotation_deg(self._timed_turn_deg(spin_ms))
            self._pose_note_rotation_cw(self._timed_turn_deg(spin_ms) * (1.0 if clockwise else -1.0))
            record = self.robot.turn_right(spin_ms) if clockwise else self.robot.turn_left(spin_ms)
            self._last_turn_dir = "right" if clockwise else "left"
            return self._decision(
                MotionAction.SEARCH,
                f"blind orbit pose guard (margin {pose_margin:.0f}cm): rotate in place to re-find pillar",
                record,
            )
        # Blind orbit arcs also do not feed the rotation invalidation: see
        # orbit_around_pillar. Stale low wall values during the orbit shorten
        # arcs near the wall side of the ring, which is protective.
        blind_speed = self._orbit_speed(wall_cm, coarse=coarse, refine=refine)
        self._pose_note_orbit_step(angle, blind_speed, turn, step_ms)
        record = self.robot.move_control(
            angle,
            blind_speed,
            turn,
            step_ms,
        )
        reason = "blind orbit clockwise/left while pillar is briefly lost" if clockwise else "blind orbit counterclockwise/right while pillar is briefly lost"
        return self._decision(MotionAction.ORBIT, reason, record)

    def fine_align_for_attack(
        self,
        gong: Detection,
        stop_area: float | None = None,
        distance: DistanceObservation | None = None,
        stop_area_ratio: float | None = None,
    ) -> MotionDecision:
        return self.approach_until_area(
            gong,
            stop_area=stop_area or self.config.gong_stop_area,
            distance=distance,
            forward_gate_key="fine_align",
            forward_gate_frames_required=self.config.fine_forward_stable_frames_required,
            forward_steer=True,
            adaptive_forward=False,
            forward_step_override_ms=self.config.fine_forward_step_ms,
            stop_area_ratio=stop_area_ratio,
        )

    def qr_view_adjust(
        self,
        target: Detection | None,
        clockwise: bool = True,
        distance: DistanceObservation | None = None,
    ) -> MotionDecision:
        wall_cm = self._wall_cm(distance)
        if self._wall_escape_pending(wall_cm):
            return self._wall_escape_decision(
                wall_cm,
                "wall safety/soft escape backward during qr view adjust",
                target=target,
                rear_clear=True,
            )
        qr_wall_limit = max(
            float(self.config.wall_soft_escape_distance_cm),
            float(self.config.qr_view_wall_escape_distance_cm),
        )
        if wall_cm is not None and wall_cm <= qr_wall_limit:
            step_ms = max(int(self.config.wall_escape_step_ms), 300)
            return self._wall_escape_decision(
                wall_cm,
                "qr view boundary guard backward before frontal alignment",
                target=target,
                backward_ms=step_ms,
                rear_clear=True,
            )

        if target is not None:
            offset = self._offset(target)
            center_band = max(20.0, float(self.config.center_deadband_px) * max(0.25, self.config.qr_view_center_deadband_ratio))
            if abs(offset) > center_band:
                return self._turn_toward(target, offset)

        speed = max(1, min(100, int(self.config.qr_view_speed)))
        turn = max(20, min(1000, abs(int(self.config.qr_view_turn))))
        step_ms = max(50, int(self.config.qr_view_step_ms))
        if clockwise:
            self._pose_note_generic_mv(self._strafe_angle("left"), speed, turn, step_ms)
            record = self.robot.move_control(self._strafe_angle("left"), speed, turn, step_ms)
            reason = "qr view adjust clockwise/left while keeping target centered"
        else:
            self._pose_note_generic_mv(self._strafe_angle("right"), speed, -turn, step_ms)
            record = self.robot.move_control(self._strafe_angle("right"), speed, -turn, step_ms)
            reason = "qr view adjust counterclockwise/right while keeping target centered"
        return self._decision(MotionAction.ORBIT, reason, record, target, self._offset(target) if target is not None else None)

    def _alignment_action(self, target: Detection) -> MotionDecision | None:
        offset = self._offset(target)
        if abs(offset) <= self.config.center_deadband_px:
            return None
        return self._turn_toward(target, offset)

    def recenter_visible_target(self, target: Detection, reason: str = "recenter visible target") -> MotionDecision:
        offset = self._offset(target)
        if abs(offset) <= self.config.center_deadband_px:
            record = self.robot.stop()
            return self._decision(MotionAction.STOP, reason, record, target, offset)
        decision = self._turn_toward(target, offset)
        return MotionDecision(
            action=decision.action,
            reason=f"{reason}: {decision.reason}",
            command=decision.command,
            target_cls=decision.target_cls,
            offset_px=decision.offset_px,
            area=decision.area,
        )

    def _align_stale_hold_decision(
        self,
        target: Detection,
        offset: float,
        desired: str,
    ) -> MotionDecision | None:
        """One stopped frame after N same-direction turns with no observed
        improvement. On a pipeline with multi-frame latency the correction
        has usually been applied but is not visible yet; turning again from
        the stale offset overshoots (board log 2026-07-07, f69-f98). Bounded:
        the streak resets after the hold, so the pattern is at worst
        turn,turn,hold,... and can never deadlock."""
        limit = int(self.config.align_stale_hold_after)
        if limit <= 0 or target.cls not in {"gong", "qrcode"}:
            return None
        watch = self._align_watch.get(target.cls)
        # Only clearly WORSENING offsets count toward the streak: the board
        # runaway grew strictly and fast (f69-f77: +30..+300 px/frame), while
        # ordinary detection jitter hovers within the epsilon band. Frames
        # inside the band neither charge nor clear the streak, and a clear
        # improvement clears it -- so simulator-style fresh-frame noise pays
        # no hold tax, but a genuine delayed-feedback ramp is still caught.
        improve_eps = max(6.0, float(target.frame_w) * 0.01)
        streak = 0
        if watch is not None:
            prev_dir, prev_abs, prev_streak = watch
            if prev_dir != desired or abs(offset) < prev_abs - improve_eps:
                streak = 0
            elif abs(offset) > prev_abs + improve_eps:
                streak = prev_streak + 1
            else:
                streak = prev_streak
        if streak >= limit:
            self._align_watch[target.cls] = (desired, abs(offset), 0)
            record = self.robot.stop()
            return self._decision(
                MotionAction.STOP,
                "alignment not converging under same-direction turns "
                "(stale frame suspected), hold for a fresh frame",
                record,
                target,
                offset,
            )
        self._align_watch[target.cls] = (desired, abs(offset), streak)
        return None

    def _reset_alignment_watch(self, cls: str | None = None) -> None:
        if cls is None:
            self._align_watch.clear()
        else:
            self._align_watch.pop(cls, None)

    def nudge_turn_toward_side(self, offset_px: float, reason: str) -> MotionDecision:
        """One bounded pure-rotation step toward the side where the target
        was last seen. Used by the fine-align lost handler as a gentle
        reacquire probe after the initial stopped holds: the target usually
        exited the frame on the side of `offset_px` after an overshoot, so a
        single short turn re-frames it without adding meaningful staleness."""
        ms = max(1, int(self.config.turn_step_ms))
        deg = self._timed_turn_deg(ms)
        if offset_px >= 0:
            self._note_turn_rotation_deg(deg)
            self._pose_note_rotation_cw(deg)
            record = self.robot.turn_right(ms)
            return self._decision(MotionAction.TURN_RIGHT, reason, record)
        self._note_turn_rotation_deg(deg)
        self._pose_note_rotation_cw(-deg)
        record = self.robot.turn_left(ms)
        return self._decision(MotionAction.TURN_LEFT, reason, record)

    def _turn_toward(self, target: Detection, offset: float) -> MotionDecision:
        desired = "left" if offset < 0 else "right"
        stale_hold = self._align_stale_hold_decision(target, offset, desired)
        if stale_hold is not None:
            return stale_hold
        hold = self._turn_flip_hold_decision(target, offset, desired)
        if hold is not None:
            return hold
        if self._fine_turn_enabled_for(target):
            turn = self._fine_turn_value(target, offset)
            speed = self._fine_turn_speed()
            self._note_turn_rotation_deg(self._timed_turn_deg(self._fine_turn_step_ms()))
            self._pose_note_rotation_cw(
                self._timed_turn_deg(self._fine_turn_step_ms()) * (1.0 if desired == "right" else -1.0)
            )
            record = self.robot.move_control(0, speed, turn, self._fine_turn_step_ms())
            action = MotionAction.TURN_LEFT if desired == "left" else MotionAction.TURN_RIGHT
            side = "left" if desired == "left" else "right"
            mode = "fine arc yaw" if speed > 0 else "fine yaw"
            return self._decision(action, f"{mode} target {side} of center", record, target, offset)
        turn_ms = self._turn_duration_ms(target, offset)
        self._note_turn_rotation_deg(self._timed_turn_deg(turn_ms))
        self._pose_note_rotation_cw(self._timed_turn_deg(turn_ms) * (1.0 if desired == "right" else -1.0))
        if desired == "left":
            record = self.robot.turn_left(turn_ms)
            return self._decision(MotionAction.TURN_LEFT, "target left of center", record, target, offset)
        record = self.robot.turn_right(turn_ms)
        return self._decision(MotionAction.TURN_RIGHT, "target right of center", record, target, offset)

    def _wall_safety_tripped(self, wall_cm: float | None) -> bool:
        return (
            self.config.wall_safety_enabled
            and wall_cm is not None
            and wall_cm <= self.config.wall_safety_distance_cm
        )

    def _wall_soft_escape_tripped(self, wall_cm: float | None) -> bool:
        return (
            self.config.wall_soft_limit_enabled
            and wall_cm is not None
            and wall_cm <= self.config.wall_soft_escape_distance_cm
        )

    def _wall_soft_slowed(self, wall_cm: float | None) -> bool:
        return (
            self.config.wall_soft_limit_enabled
            and wall_cm is not None
            and wall_cm <= self.config.wall_soft_slow_distance_cm
        )

    def _wall_soft_projected_slow(self, wall_cm: float | None, ms: int) -> bool:
        if not self.config.wall_soft_limit_enabled or wall_cm is None:
            return False
        travel_cm = self._estimated_forward_travel_cm(ms)
        projected_cm = float(wall_cm) - travel_cm
        return projected_cm <= float(self.config.wall_soft_slow_distance_cm)

    def _offset(self, target: Detection) -> float:
        center_x, _ = target.center
        return center_x - (target.frame_w / 2.0)

    def _default_stop_area(self, cls: str) -> float:
        if cls == "gong":
            return self.config.gong_stop_area
        if cls == "qrcode":
            return self.config.qrcode_scan_stop_area
        if cls == "label":
            return self.config.label_fallback_stop_area
        return self.config.pillar_stop_area

    def _effective_stop_area(
        self,
        stop_area: float,
        target: Detection,
        *,
        stop_area_ratio: float | None = None,
    ) -> float:
        frame_area = max(1.0, float(target.frame_w * target.frame_h))
        max_ratio = max(0.05, min(0.98, float(self.config.max_stop_area_ratio)))
        ratio = stop_area_ratio
        if ratio is None and target.cls == "gong" and self.config.gong_stop_area_ratio > 0:
            ratio = self.config.gong_stop_area_ratio
        if ratio is None and target.cls == "qrcode" and self.config.qrcode_scan_stop_area_ratio > 0:
            ratio = self.config.qrcode_scan_stop_area_ratio
        if ratio is not None and ratio > 0:
            min_ratio = 0.003 if target.cls == "qrcode" else 0.01
            return min(frame_area * max(min_ratio, float(ratio)), frame_area * max_ratio)
        return min(float(stop_area), frame_area * max_ratio)

    def _left_forward_orbit_angle(self) -> int:
        if self.config.orbit_left_angle_deg is not None:
            return max(0, min(360, int(self.config.orbit_left_angle_deg)))
        bias = max(0, min(45, int(self.config.orbit_forward_bias_deg)))
        return (270 + bias) % 360

    def _right_forward_orbit_angle(self) -> int:
        if self.config.orbit_right_angle_deg is not None:
            return max(0, min(360, int(self.config.orbit_right_angle_deg)))
        bias = max(0, min(45, int(self.config.orbit_forward_bias_deg)))
        return (90 - bias) % 360

    def _orbit_angle_for_zone(self, *, clockwise: bool, zone: str) -> int:
        if self.config.orbit_left_angle_deg is None and self.config.orbit_right_angle_deg is None:
            if clockwise:
                return {"too_close": 225, "ok": self._left_forward_orbit_angle(), "too_far": 315}[zone]
            return {"too_close": 135, "ok": self._right_forward_orbit_angle(), "too_far": 45}[zone]

        adjust = max(0, min(60, int(self.config.orbit_radius_adjust_deg)))
        ok = self._left_forward_orbit_angle() if clockwise else self._right_forward_orbit_angle()
        if clockwise:
            return {"too_close": (ok - adjust) % 360, "ok": ok, "too_far": (ok + adjust) % 360}[zone]
        return {"too_close": (ok + adjust) % 360, "ok": ok, "too_far": (ok - adjust) % 360}[zone]

    def _orbit_recenter_deadband_px(self, pillar: Detection) -> float:
        ratio_band = float(pillar.frame_w) * max(0.02, float(self.config.orbit_recenter_deadband_ratio))
        return max(float(self.config.center_deadband_px), float(self.config.orbit_recenter_deadband_min_px), ratio_band)

    def _turn_duration_ms(self, target: Detection, offset: float) -> int:
        max_ms = max(1, int(self.config.turn_step_ms))
        min_ms = min(max_ms, max(1, int(self.config.min_turn_step_ms)))
        full_offset = max(1.0, target.frame_w * max(0.05, self.config.turn_full_offset_ratio))
        ratio = min(1.0, abs(offset) / full_offset)
        return int(round(min_ms + (max_ms - min_ms) * ratio))

    def _forward_steer_action(
        self,
        target: Detection,
        offset: float,
        stop_area: float,
        *,
        wall_cm: float | None = None,
        ignore_stop_area: bool = False,
        forward_step_override_ms: int | None = None,
    ) -> MotionDecision | None:
        max_offset = max(1.0, float(target.frame_w) * max(0.05, self.config.fine_steer_max_offset_ratio))
        if target.cls == "gong" and not self.config.gong_arc_steer_enabled:
            # Forward+turn arcs are uncalibrated on this chassis and slip
            # laterally; never steer toward the gong with them.
            return None
        if abs(offset) > max_offset:
            return None
        if not ignore_stop_area and target.area >= stop_area:
            return None
        turn_ratio = max(-1.0, min(1.0, offset / max_offset))
        turn = int(round(turn_ratio * max(1, int(self.config.fine_steer_turn_max))))
        if turn == 0:
            return None
        desired = "right" if turn > 0 else "left"
        hold = self._turn_flip_hold_decision(target, offset, desired)
        if hold is not None:
            return hold
        steer_speed = self.config.gong_steer_speed if target.cls == "gong" and self.config.gong_steer_speed > 0 else self.config.fine_steer_speed
        speed = max(1, min(100, int(steer_speed)))
        ms = self._forward_step_ms(
            target,
            wall_cm,
            adaptive=False,
            base_override_ms=forward_step_override_ms,
        )
        record = self._move_forward(ms, wall_cm, speed=speed, turn=turn)
        return self._decision(MotionAction.APPROACH_ARC, "forward steer toward target", record, target, offset)

    def _approach_center_deadband_px(self, target: Detection) -> float:
        if target.cls == "gong" and self.config.gong_center_deadband_px > 0:
            return max(8.0, float(self.config.gong_center_deadband_px))
        return float(self.config.center_deadband_px)

    def _move_forward(
        self,
        ms: int,
        wall_cm: float | None,
        *,
        speed: int | None = None,
        turn: int = 0,
    ) -> CommandRecord:
        profile_speed: int | None = None
        if self.config.calibrated_forward_enabled:
            profile_speed = int(speed if speed is not None else self.config.calibrated_forward_speed)
        profile = self._calibrated_profile_for_speed(profile_speed) if profile_speed is not None else None
        if profile is not None:
            _p_speed, p_angle, p_turn = profile
            command_speed = max(1, min(100, int(profile_speed)))
            # The profile turn was measured at this speed; it is used as-is.
            # Linear turn scaling across speeds was removed on purpose:
            # mecanum drift is not linear in speed, and applying the speed-50
            # compensation at speeds 20-40 injected drift into a chassis that
            # tracks straight there (board calibration 2026-07-05).
            command_turn = max(-1000, min(1000, int(turn) + int(p_turn)))
            record = self.robot.move_control(
                max(0, min(360, int(p_angle))),
                command_speed,
                command_turn,
                ms,
            )
        elif speed is not None or turn != 0:
            command_speed = max(1, min(100, int(speed if speed is not None else self.config.fine_steer_speed)))
            record = self.robot.move_control(0, command_speed, max(-1000, min(1000, int(turn))), ms)
        else:
            record = self.robot.move_forward(ms)
        forward_speed = profile_speed if profile is not None else (speed if speed is not None else int(self.config.calibrated_forward_reference_speed))
        rate_cm_s = (float(self.config.calibrated_forward_mm_per_s) / 10.0) * (
            max(1, int(forward_speed)) / max(1.0, float(self.config.calibrated_forward_reference_speed))
        )
        self._pose_note_translation(0.0, rate_cm_s * (max(0, int(ms)) / 1000.0))
        self._note_forward_motion(ms, wall_cm)
        return record

    def _calibrated_profiles(self) -> tuple[tuple[int, int, int], ...]:
        profiles = tuple(
            (int(p_speed), int(p_angle), int(p_turn))
            for p_speed, p_angle, p_turn in self.config.calibrated_forward_profiles
        )
        if profiles:
            return profiles
        if self.config.calibrated_forward_enabled:
            return (
                (
                    int(self.config.calibrated_forward_speed),
                    int(self.config.calibrated_forward_angle),
                    int(self.config.calibrated_forward_turn),
                ),
            )
        return ()

    def _calibrated_profile_for_speed(self, speed: int | None) -> tuple[int, int, int] | None:
        if speed is None:
            return None
        profiles = self._calibrated_profiles()
        if not profiles:
            return None
        nearest = min(profiles, key=lambda profile: abs(profile[0] - int(speed)))
        tolerance = max(0, int(self.config.calibrated_forward_speed_tolerance))
        if abs(nearest[0] - int(speed)) > tolerance:
            return None
        return nearest

    def _strafe_angle(self, direction: str) -> int:
        if direction == "left":
            return max(0, min(360, int(self.config.strafe_left_angle)))
        if direction == "right":
            return max(0, min(360, int(self.config.strafe_right_angle)))
        raise ValueError("strafe direction must be 'left' or 'right'")

    def _wall_cm(self, distance: DistanceObservation | None) -> float | None:
        current = distance.wall_distance_cm if distance is not None else None
        max_age = max(0, int(self.config.wall_stale_max_age_frames))
        if current is not None:
            age = max(0, int(distance.age_frames if distance is not None else 0))
            self._last_wall_cm = float(current)
            self._last_wall_age_frames = age
            if age <= max_age:
                self._wall_unknown_forward_steps = 0
                # Fresh observation: the estimate now belongs to the current
                # heading, so the rotation counter restarts. The blind
                # backward budget is NOT reset here -- seeing the front wall
                # says nothing about the unmeasured rear clearance.
                self._stale_wall_turn_deg = 0.0
                return float(current)
        else:
            self._last_wall_age_frames += 1

        if (
            self.config.wall_stale_fallback_enabled
            and self._last_wall_cm is not None
            and self._last_wall_age_frames <= max_age
            and not self._stale_wall_rotation_exceeded()
        ):
            return self._last_wall_cm
        return None

    def _note_forward_motion(self, ms: int, wall_cm: float | None) -> None:
        # Forward travel re-opens rear clearance: the blind-backward counter
        # tracks NET rearward displacement, so forwards subtract from it.
        self._blind_backward_ms_since_wall_obs = max(
            0, self._blind_backward_ms_since_wall_obs - max(0, int(ms))
        )
        if wall_cm is None:
            self._wall_unknown_forward_steps += 1
            return
        self._wall_unknown_forward_steps = 0
        if self._last_wall_cm is not None:
            self._last_wall_cm = max(0.0, self._last_wall_cm - self._wall_motion_delta_cm(ms))
            self._last_wall_age_frames += 1

    def _note_backward_motion(self, ms: int) -> None:
        if self._last_wall_cm is not None:
            self._last_wall_cm += self._wall_motion_delta_cm(ms)
            self._last_wall_age_frames += 1
        self._pose_note_translation(
            180.0,
            (float(self.config.calibrated_forward_mm_per_s) / 10.0) * (max(0, int(ms)) / 1000.0),
            drift=0.25,
        )
        # NOTE: this used to reset _wall_unknown_forward_steps, which re-armed
        # a full-length (550 ms ~= 29 cm) wall-blind forward commit after
        # every 180 ms backoff in a distance-blind stretch. The counter now
        # only resets when a wall estimate is actually observed (_wall_cm).
        # Every timed backward is blind with respect to the rear wall; count
        # it against the escape budget regardless of which path issued it.
        self._blind_backward_ms_since_wall_obs += max(0, int(ms))

    def _wall_motion_delta_cm(self, ms: int) -> float:
        decay = max(0.0, float(self.config.wall_stale_forward_decay_cm_per_100ms))
        return (max(0, int(ms)) / 100.0) * decay

    def _estimated_forward_travel_cm(self, ms: int, speed: int | None = None) -> float:
        command_speed = speed if speed is not None else int(self.config.calibrated_forward_reference_speed)
        rate_cm_s = (float(self.config.calibrated_forward_mm_per_s) / 10.0) * (
            max(1, int(command_speed)) / max(1.0, float(self.config.calibrated_forward_reference_speed))
        )
        return rate_cm_s * (max(0, int(ms)) / 1000.0)

    def _pillar_like_stop_reason(
        self,
        target: Detection,
        trusted_pillar_cm: float | None,
        threshold_cm: float,
        *,
        suppress_visual_close: bool = False,
    ) -> str | None:
        """Return a stop reason when the pillar-like target is reached.

        Both stop paths require consecutive-frame confirmation so a single
        noisy distance sample or one clipped bbox cannot end the approach.
        """
        confirms_needed = max(1, int(self.config.distance_stop_confirm_frames))
        if trusted_pillar_cm is not None and trusted_pillar_cm <= threshold_cm:
            count = self._distance_stop_confirms_by_cls.get(target.cls, 0) + 1
            self._distance_stop_confirms_by_cls[target.cls] = count
            if count >= confirms_needed:
                self._distance_stop_confirms_by_cls.pop(target.cls, None)
                return "pillar distance reached stop threshold (distance_stop)"
        else:
            self._distance_stop_confirms_by_cls.pop(target.cls, None)

        close_needed = max(1, int(self.config.visual_close_confirm_frames))
        if not suppress_visual_close and self._target_is_visually_close(target):
            count = self._visual_close_confirms_by_cls.get(target.cls, 0) + 1
            self._visual_close_confirms_by_cls[target.cls] = count
            if count >= close_needed:
                self._visual_close_confirms_by_cls.pop(target.cls, None)
                return "target visually close, distance reached stop threshold (visual_close_stop)"
        else:
            self._visual_close_confirms_by_cls.pop(target.cls, None)
        return None

    def _trusted_pillar_cm(self, distance: DistanceObservation | None, target: Detection) -> float | None:
        """Pillar distance is only trusted when fresh and spatially consistent."""
        if distance is None:
            return None
        if distance.age_frames > max(0, int(self.config.distance_trust_max_age_frames)):
            return None
        pillar_cm = distance.pillar_distance_cm
        if pillar_cm is None:
            return None
        if not self._distance_feature_overlaps_target(distance, target):
            return None
        return pillar_cm

    def _distance_feature_overlaps_target(self, distance: DistanceObservation, target: Detection) -> bool:
        features = distance.features or {}
        try:
            rx = float(features["red_bbox_x"])
            ry = float(features["red_bbox_y"])
            rw = float(features["red_bbox_w"])
            rh = float(features["red_bbox_h"])
        except (KeyError, TypeError, ValueError):
            # Older model outputs without red bbox features: keep previous
            # behavior and accept the distance.
            return True
        if rw <= 0 or rh <= 0:
            return False
        ix1 = max(target.x1, rx)
        iy1 = max(target.y1, ry)
        ix2 = min(target.x2, rx + rw)
        iy2 = min(target.y2, ry + rh)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        overlap_ratio = inter / max(1.0, rw * rh)
        return overlap_ratio >= self.config.distance_feature_min_overlap

    def _target_is_visually_close(self, target: Detection) -> bool:
        frame_area = max(1.0, float(target.frame_w * target.frame_h))
        height_ratio = target.height / max(1.0, float(target.frame_h))
        width_ratio = target.width / max(1.0, float(target.frame_w))
        area_ratio = target.area / frame_area
        cues = 0
        if height_ratio >= self.config.close_height_ratio:
            cues += 1
        if width_ratio >= self.config.close_width_ratio:
            cues += 1
        if area_ratio >= self.config.close_area_ratio:
            cues += 1
        if cues >= max(1, int(self.config.visual_close_min_cues)):
            return True
        # Clipping alone is not proof of closeness (camera pitch or partial
        # view can clip a distant pillar); require a meaningful area as well.
        clipped_top = target.y1 <= 1.0 and height_ratio >= 0.35
        clipped_bottom = target.y2 >= target.frame_h - 2.0 and height_ratio >= 0.35
        if (clipped_top or clipped_bottom) and area_ratio >= self.config.close_area_ratio * 0.75:
            return True
        return False

    def _pillar_standoff_zone(self, pillar: Detection, distance: DistanceObservation | None) -> str:
        visual_pillar_cm = self._visual_pillar_cm(pillar)
        trusted_pillar_cm = self._trusted_pillar_cm(distance, pillar)
        pillar_cm = visual_pillar_cm if visual_pillar_cm is not None else trusted_pillar_cm
        if pillar_cm is not None:
            if pillar_cm < self.config.pillar_standoff_min_cm:
                return "too_close"
            if pillar_cm > self.config.pillar_standoff_max_cm:
                return "too_far"
            return "ok"

        height_ratio = pillar.height / max(1.0, float(pillar.frame_h))
        area_ratio = pillar.area / max(1.0, float(pillar.frame_w * pillar.frame_h))
        if height_ratio >= self.config.close_height_ratio or area_ratio >= self.config.close_area_ratio:
            return "too_close"
        if height_ratio < 0.25:
            return "too_far"
        return "ok"

    def _visual_pillar_cm(self, target: Detection) -> float | None:
        if target.cls != "pillar":
            return None
        if not self.config.pillar_bbox_distance_enabled or not self.config.pillar_bbox_distance_samples:
            return None
        key = self._pillar_bbox_distance_key(target)
        return _interpolate_distance_samples(self.config.pillar_bbox_distance_samples, key)

    def _pillar_bbox_distance_key(self, target: Detection) -> float:
        frame_area = max(1.0, float(target.frame_w * target.frame_h))
        height_ratio = target.height / max(1.0, float(target.frame_h))
        area_ratio = target.area / frame_area
        bottom_norm = target.y2 / max(1.0, float(target.frame_h))
        clipped = (
            target.x1 <= 1.0
            or target.y1 <= 1.0
            or target.x2 >= target.frame_w - 2.0
            or target.y2 >= target.frame_h - 2.0
        )
        if not clipped and height_ratio < 0.92:
            return float(height_ratio)
        return float(0.92 + 0.55 * min(1.0, area_ratio) + 0.12 * max(0.0, bottom_norm - 0.85))

    def _orbit_turn_value(self, pillar: Detection, base_turn: int) -> int:
        offset_ratio = self._offset(pillar) / max(1.0, float(pillar.frame_w) / 2.0)
        correction = int(round(offset_ratio * 180.0))
        return max(-1000, min(1000, int(base_turn + correction)))

    def _forward_progress_blocked(self, target: Detection) -> bool:
        max_stagnant = self.config.max_forward_steps_without_area_growth
        if max_stagnant <= 0:
            return False
        previous = self._last_forward_area_by_cls.get(target.cls)
        if previous is None or target.area >= previous * (1.0 + self.config.min_area_growth_ratio):
            self._stagnant_forward_steps_by_cls[target.cls] = 0
            self._forward_stable_steps_by_cls[target.cls] = self._forward_stable_steps_by_cls.get(target.cls, 0) + 1
        else:
            self._stagnant_forward_steps_by_cls[target.cls] = self._stagnant_forward_steps_by_cls.get(target.cls, 0) + 1
            self._forward_stable_steps_by_cls[target.cls] = 0
        self._last_forward_area_by_cls[target.cls] = target.area
        return self._stagnant_forward_steps_by_cls.get(target.cls, 0) >= max_stagnant

    def _reset_forward_progress(self, cls: str) -> None:
        self._last_forward_area_by_cls.pop(cls, None)
        self._stagnant_forward_steps_by_cls.pop(cls, None)
        self._forward_stable_steps_by_cls.pop(cls, None)

    def _forward_step_ms(
        self,
        target: Detection,
        wall_cm: float | None,
        adaptive: bool = True,
        base_override_ms: int | None = None,
    ) -> int:
        base = max(50, int(self.config.forward_step_ms if base_override_ms is None else base_override_ms))
        # Pose-guard on approach forwards: STOP-level margin only (robot is
        # practically at a wall, e.g. a wall-adjacent spawn taking its first
        # long blind commit toward a distant pillar). The SLOW-level cap was
        # tried and reverted: it bought no wall clearance in sweeps but
        # chaotically reshuffled trajectories into search-starvation long
        # tails (a 139-frame case ballooned to 999). Wall-mounted targets
        # (gong/qrcode) stay exempt entirely.
        pose_floor = target.cls not in {"gong", "qrcode"} and self._pose_margin_stop()
        if self._wall_soft_slowed(wall_cm) or pose_floor:
            return max(50, min(base, int(self.config.wall_soft_forward_cap_ms)))
        if self._unknown_wall_forward_cap_active(wall_cm):
            return max(50, min(base, int(self.config.wall_soft_forward_cap_ms)))
        if not adaptive:
            return base
        max_ms = max(base, int(self.config.max_forward_step_ms))
        if max_ms <= base:
            return base
        stable = self._forward_stable_steps_by_cls.get(target.cls, 0)
        required = max(1, int(self.config.forward_stable_growth_frames))
        if stable < required:
            return base
        growth_steps = stable - required + 1
        grown = base + growth_steps * max(0, int(self.config.forward_step_growth_ms))
        return max(50, min(max_ms, grown))

    def _unknown_wall_forward_cap_active(self, wall_cm: float | None) -> bool:
        limit = int(self.config.wall_unknown_forward_cap_after_steps)
        return (
            self.config.wall_soft_limit_enabled
            and wall_cm is None
            and limit >= 0
            and self._wall_unknown_forward_steps >= limit
        )

    def _orbit_turn_setting(self, *, refine: bool = False) -> int:
        if refine and int(self.config.label_refine_orbit_turn) > 0:
            return int(self.config.label_refine_orbit_turn)
        return int(self.config.orbit_turn)

    def _orbit_speed(self, wall_cm: float | None, coarse: bool = False, refine: bool = False) -> int:
        speed = max(1, min(100, int(self.config.orbit_speed)))
        if refine and int(self.config.label_refine_orbit_speed) > 0:
            speed = max(1, min(100, int(self.config.label_refine_orbit_speed)))
        if coarse:
            speed = max(speed, max(1, min(100, int(self.config.label_orbit_coarse_speed))))
        # Near a wall the orbit is shortened by _orbit_step_ms, but the speed
        # (and therefore the speed:turn ratio) must NOT change: the arc was
        # physically calibrated as a (speed, turn) pair, and halving only the
        # speed turned the measured 45-degree circle into an uncalibrated
        # spiral every time the wall-soft limit fired. A shorter step of the
        # SAME arc is the safe way to slow down next to a wall.
        return speed

    def _orbit_step_ms(
        self,
        wall_cm: float | None,
        coarse: bool = False,
        refine: bool = False,
        override_ms: int | None = None,
    ) -> int:
        if override_ms is not None:
            step_ms = max(50, int(override_ms))
        else:
            step_ms = max(50, int(self.config.orbit_step_ms))
            if refine and int(self.config.label_refine_orbit_step_ms) > 0:
                step_ms = max(50, int(self.config.label_refine_orbit_step_ms))
            if coarse:
                step_ms = max(step_ms, max(50, int(self.config.label_orbit_coarse_step_ms)))
        if self._wall_soft_slowed(wall_cm):
            return max(50, min(step_ms, int(self.config.wall_soft_forward_cap_ms)))
        return step_ms

    def _turn_flip_hold_decision(
        self,
        target: Detection,
        offset: float,
        desired: str,
    ) -> MotionDecision | None:
        flip_threshold = self.config.center_deadband_px * max(1.0, self.config.direction_flip_deadband_ratio)
        if (
            self._last_turn_dir is not None
            and self._last_turn_dir != desired
            and abs(offset) < flip_threshold
        ):
            if self._pending_turn_dir == desired:
                self._pending_turn_count += 1
            else:
                self._pending_turn_dir = desired
                self._pending_turn_count = 1
            if self._pending_turn_count < max(1, int(self.config.direction_flip_confirm_frames)):
                previous_turn_dir = self._last_turn_dir
                record = self.robot.stop()
                return self._decision(
                    MotionAction.STOP,
                    f"direction flip suppressed near center (last={previous_turn_dir}, want={desired})",
                    record,
                    target,
                    offset,
                )
        self._pending_turn_dir = None
        self._pending_turn_count = 0
        self._last_turn_dir = desired
        return None

    def _fine_turn_enabled_for(self, target: Detection) -> bool:
        return (
            self.config.fine_turn_control_enabled
            and self._fine_turn_speed() > 0
            and target.cls in {"gong", "qrcode"}
        )

    def _fine_turn_speed(self) -> int:
        return max(0, min(100, int(self.config.fine_turn_speed)))

    def _fine_turn_step_ms(self) -> int:
        return max(50, min(1000, int(self.config.fine_turn_step_ms)))

    def _fine_turn_value(self, target: Detection, offset: float) -> int:
        max_turn = max(1, min(1000, int(self.config.fine_turn_max_turn)))
        min_turn = max(1, min(max_turn, int(self.config.fine_turn_min_turn)))
        full_offset = max(1.0, target.frame_w * max(0.05, self.config.turn_full_offset_ratio))
        ratio = min(1.0, abs(offset) / full_offset)
        magnitude = int(round(min_turn + (max_turn - min_turn) * ratio))
        return -magnitude if offset < 0 else magnitude

    def _forward_gate_allows(self, key: str | None, required: int) -> bool:
        if key is None or required <= 1:
            return True
        count = self._forward_gate_frames_by_key.get(key, 0) + 1
        if count < required:
            self._forward_gate_frames_by_key[key] = count
            return False
        self._forward_gate_frames_by_key[key] = 0
        return True

    def _reset_forward_gate(self, key: str | None) -> None:
        if key is not None:
            self._forward_gate_frames_by_key.pop(key, None)

    def _decision(
        self,
        action: MotionAction,
        reason: str,
        record: CommandRecord,
        target: Detection | None = None,
        offset: float | None = None,
    ) -> MotionDecision:
        return MotionDecision(
            action=action,
            reason=reason,
            command=record.command,
            target_cls=target.cls if target else None,
            offset_px=offset,
            area=target.area if target else None,
        )


def _interpolate_distance_samples(samples: tuple[tuple[float, float], ...], key: float) -> float | None:
    clean = sorted(
        (float(sample_key), float(distance_cm))
        for sample_key, distance_cm in samples
        if distance_cm > 0
    )
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0][1]
    if key <= clean[0][0]:
        return clean[0][1]
    if key >= clean[-1][0]:
        return clean[-1][1]
    for (left_key, left_cm), (right_key, right_cm) in zip(clean, clean[1:]):
        if left_key <= key <= right_key:
            span = max(1e-9, right_key - left_key)
            ratio = (key - left_key) / span
            return left_cm + ratio * (right_cm - left_cm)
    return clean[-1][1]
