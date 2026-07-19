from __future__ import annotations

import re
from dataclasses import dataclass, field

_TIMED_TURN_RE = re.compile(r"(cw|cc)(\d+)$")
_MV_RE = re.compile(r"mv(-?\d+),(-?\d+),(-?\d+),(\d+)$")


@dataclass
class TaskContext:
    target_gong_id: int | None = None
    action_key: str | None = None
    action_command: str | None = None
    voice_command_sent: bool = False
    qr_confirmed: bool = False
    confirmed_gong_id: int | None = None
    excluded_gong_ids: set[int] = field(default_factory=set)
    excluded_gong_anchors: list[tuple[float, float]] = field(default_factory=list)
    excluded_gong_anchor_meta: list[tuple[float, int]] = field(default_factory=list)
    gong_exclusion_radius_px: float = 260.0
    max_excluded_gong_anchors: int = 4
    attack_attempts: int = 0
    max_attack_attempts: int = 3
    hit_judge_delay_frames: int = 0
    hit_judge_wait_remaining: int = 0
    # 2026-07-07 "mission complete after attack" semantics: there are only
    # two gongs on the field; once the QR-confirmed gong has been attacked
    # the mission is over. The visual hit judge is a conservative
    # frame-difference placeholder, so a False/None verdict must never send
    # the robot back to gong search.
    attack_complete_is_terminal: bool = True
    hit_judge_timeout_frames: int = 8
    hit_judge_none_frames: int = 0
    # Extra decision-frame settle for the post-mismatch sibling search turn
    # steps (camera pipeline lags ~4-5 frames; without the extra wait the
    # gong sweeps through the stale decision frames unseen).
    qr_mismatch_search_extra_settle_ms: int = 0
    pending_extra_settle_ms: int = 0
    pillar_search_steps: int = 0
    gong_search_steps: int = 0
    label_orbit_steps: int = 0
    label_orbit_recoveries: int = 0
    label_orbit_clockwise: bool = True
    label_ready_frames: int = 0
    # Consecutive OCR-gate failures while the label stays visible; past
    # label_gate_force_ocr_steps the gate is bypassed (anti-starvation for
    # low-contrast labels, e.g. on the yellow pillar).
    label_gate_fail_streak: int = 0
    label_gate_force_ocr_steps: int = 12
    # Non-resetting orbit budget: label glimpses reset the per-leg budget,
    # so a flickering label could keep the robot circling forever. This
    # counter only resets on recovery/OCR-confirm and forces a viewpoint
    # change once exceeded.
    label_orbit_total_steps: int = 0
    max_label_orbit_total_steps: int = 120
    # Label overshoot recovery: step index when the label was last seen in
    # CIRCLE_SEARCH_LABEL, and whether the one-shot reversed backstep has
    # already been spent for the current sighting.
    label_last_seen_step: int | None = None
    label_visible_streak: int = 0
    label_last_visible_streak: int = 0
    label_backstep_used: bool = False
    label_backstep_last_step: int | None = None
    # Tilt-directed label refinement is intentionally resistant to one-frame
    # sign noise. A pending direction must be seen repeatedly before the robot
    # reverses its orbit direction near the label.
    label_refine_pending_clockwise: bool | None = None
    label_refine_flip_seen_frames: int = 0
    # Bounded backward steps taken in SCAN_QR because the code was too close
    # to decode (clipped or frame-filling).
    qr_too_close_backoffs: int = 0
    label_ocr_defer_frames: int = 3
    # When text-tilt estimation is unavailable, do not treat a merely centered
    # YOLO box as frontal immediately. Low-contrast / non-red pillar cases
    # often miss the tilt cue, so spend a few extra small orbit refinements
    # before OCR, then force OCR to avoid starvation.
    label_ocr_no_tilt_defer_frames: int = 5
    label_ocr_no_tilt_force_after_ready_frames: int = 10
    # White-paper / black-text frontality gate. A centered YOLO label can
    # still be a side view; this score uses the white label rectangle and
    # black text span when available.
    label_ocr_min_frontality_score: float = 0.45
    label_ocr_frontality_force_after_ready_frames: int = 10
    label_ocr_force_after_ready_frames: int = 12
    label_ocr_max_tilt_deg: float = 8.0
    ocr_failures: int = 0
    ocr_angle_recoveries: int = 0
    pillar_approach_steps: int = 0
    gong_approach_steps: int = 0
    pillar_lost_frames: int = 0
    gong_lost_frames: int = 0
    label_lost_frames: int = 0
    pillar_last_offset_px: float | None = None
    gong_last_offset_px: float | None = None
    # Consecutive-detection confirmation before search -> approach.
    pillar_seen_frames: int = 0
    gong_seen_frames: int = 0
    min_target_confirm_frames: int = 2
    gong_confirm_frames_required: int = 2
    # After the gong was lost inside APPROACH_GONG / FINE_ALIGN, a reappearing
    # target must be seen for this many consecutive frames before motion
    # resumes. A single-frame ghost (reflection, YOLO residue) may not drive
    # forward motion.
    gong_reacquire_confirm_frames: int = 2
    gong_reacquire_seen_frames: int = 0
    # Only losses longer than this trigger the reacquire confirmation. Short
    # flickers (reflective-gong dropout, single missed YOLO frames) resume
    # immediately; the confirmation targets the long-loss case where a
    # different object could have entered the anchored region.
    gong_reacquire_after_lost_frames: int = 2
    # Confidence floors for motion-driving gong/qrcode detections. YOLO false
    # positives on reflective surfaces typically score low; these floors keep
    # them from steering the robot. They do NOT affect QR decode crops.
    gong_min_conf: float = 0.35
    qrcode_min_conf: float = 0.25
    # Consecutive ready frames required in FINE_ALIGN before attacking.
    attack_stable_frames: int = 0
    attack_stable_frames_required: int = 2
    # After a QR mismatch, ignore gong/qrcode candidates for this many search
    # steps so the robot keeps turning away instead of re-locking the same gong.
    qr_mismatch_search_steps: int = 3
    qr_mismatch_suppress_steps: int = 0
    qr_mismatch_search_direction: str = "right"
    qr_mismatch_follow_search_direction: bool = False
    qr_mismatch_anchor_release_steps: int = 12
    pending_qr_reject_turn_command: str | None = None
    qr_view_recovery_steps: int = 0
    qr_view_clockwise: bool = True
    # After a target QR is confirmed, bind fine alignment to the same visual
    # target instead of re-picking the largest gong when both gongs are visible.
    gong_candidate_anchor: tuple[float, float] | None = None
    gong_candidate_anchor_max_distance_px: float = 220.0
    confirmed_gong_anchor: tuple[float, float] | None = None
    confirmed_gong_anchor_max_distance_px: float = 180.0
    # --- Anchor aging ---------------------------------------------------
    # Pixel anchors are only meaningful while the camera viewpoint is close
    # to the one where they were recorded. Anchors expire by step age and by
    # accumulated commanded rotation since they were recorded.
    step_index: int = 0
    anchor_max_age_steps: int = 15
    anchor_max_rotation_deg: float = 30.0
    gong_candidate_anchor_step: int | None = None
    gong_candidate_anchor_heading_deg: float | None = None
    confirmed_gong_anchor_step: int | None = None
    confirmed_gong_anchor_heading_deg: float | None = None
    # --- Commanded-heading dead reckoning --------------------------------
    # Heading is integrated from the calibrated timed-turn commands only
    # (cw/cc/s90/n90). mv turn-rate contributions are not calibrated and are
    # intentionally ignored; in the align-then-commit gong flow all real
    # rotation goes through cw/cc, so the estimate is accurate where it is
    # actually used. Sign convention: cw/s90 increases heading (clockwise).
    estimated_heading_deg: float = 0.0
    turn_deg_per_ms: float = 90.0 / 700.0
    pixels_per_degree: float = 19.7
    # Bearing sectors (deg, absolute commanded-heading frame) of gongs whose
    # QR decoded to the wrong id. Candidates inside a sector are ignored
    # until the sector expires.
    wrong_gong_headings: list[tuple[float, int]] = field(default_factory=list)
    # Consecutive search steps in which the wrong-bearing sector filtered
    # out every gong/qrcode candidate. When both gongs sit on the same side
    # with a small angular separation, the sector cannot distinguish them;
    # past the bypass threshold the sector becomes a preference instead of a
    # hard filter so the search can never starve into an endless spin.
    sector_starved_steps: int = 0
    wrong_gong_sector_bypass_after_steps: int = 5
    # Same gong id rejected repeatedly: escalate the cooldown so the robot
    # travels further before re-engaging instead of ping-ponging on it.
    last_rejected_gong_id: int | None = None
    same_gong_reject_count: int = 0
    # From this many rejections of the same gong id, schedule a real
    # relocation (backoff -> pending 90 deg turn -> calibrated straight
    # drive) instead of only lengthening the cooldown: when the correct gong
    # is not visible from the current pose, cooldown alone relocks the same
    # wrong gong forever (board log boot_0c3b198d frames 175-243).
    qr_reject_reposition_after_rejects: int = 2
    qr_reject_reposition_forward_ms: int = 0
    pending_qr_reject_forward_ms: int = 0
    # --- Sibling-switch frontal reposition (2026-07-07) --------------------
    # Same-wall sibling gongs: after a QR mismatch the robot stands at
    # QR-scan range (~30-40 cm) in front of the REJECTED gong. Turning
    # toward the sibling and driving forward from there approaches almost
    # PARALLEL to the wall: the chassis clips the wall and arrives at a QR
    # incidence so steep that in-place rotation can never make the code
    # frontal (board symptom 2026-07-07). The sibling switch therefore
    # schedules a bounded frontal reposition first:
    #   1) one bounded backward off the gong wall (skipped when the front
    #      wall is already >= sibling_switch_min_standoff_cm), then
    #   2) wall-facing strafe steps (turn=0) until the sibling gong is
    #      roughly centered in the frame,
    # and only then the normal straight-on approach + QR scan.
    sibling_switch_backoff_ms: int = 700
    sibling_switch_min_standoff_cm: float = 60.0
    sibling_switch_strafe_max_steps: int = 8
    pending_sibling_backoff_ms: int = 0
    pending_sibling_strafe_steps: int = 0
    sibling_strafe_direction: str | None = None
    # Turn-away path variant of the same fix: after a mismatch + turn-away,
    # the next gong candidate is often re-locked while the robot is still
    # deep inside the gong-wall band with a heading far from the wall
    # normal. Approaching straight from there is the wall-parallel drive
    # that hit the wall on the board. When this flag is armed (set on every
    # turn-away reject) and the re-lock happens with the front wall close or
    # unknown AND the gong already looming large, one bounded backward
    # restores standoff before the approach begins.
    post_mismatch_standoff_pending: bool = False
    post_mismatch_standoff_min_gong_height_ratio: float = 0.20
    # With NO front-wall estimate the restore must not fire on distant
    # re-locks, so it additionally requires a near-filling gong.
    post_mismatch_standoff_unknown_wall_gong_height_ratio: float = 0.45
    wrong_gong_sector_deg: float = 50.0
    wrong_gong_heading_max_age_steps: int = 120
    max_wrong_gong_headings: int = 2
    # --- QR metric distance / blind attack commit ------------------------
    # Populated by the state machine when the camera focal length and the
    # physical QR side length are calibrated. Zero/None means "unknown".
    last_qr_distance_mm: float | None = None
    last_qr_distance_step: int | None = None
    qr_distance_max_age_steps: int = 6
    blind_commit_done: bool = False
    # --- Forward-guard audit ---------------------------------------------
    # Counts steps where a forward-type command was issued in a gong state
    # without a qualifying gong/qrcode detection in the same frame. The
    # structural fixes should keep this at zero; a non-zero value in the
    # runtime log means a code path regressed and must be investigated.
    forward_guard_trips: int = 0
    last_forward_guard_reason: str | None = None
    max_pillar_search_steps: int = 12
    max_gong_search_steps: int = 20
    # --- Mission-level bounded recovery (expert fix 2026-07-06) -----------
    # Every bounded-search/approach limit used to end the mission in a
    # terminal ERROR; in a match, standing still is the worst outcome.
    # When retries remain, the state machine resets the exhausted counters,
    # takes one wall-checked calibrated reposition drive (retrying from the
    # exact failing pose replays the exact failure), and re-enters the
    # earliest state consistent with confirmed progress. Task knowledge
    # (OCR task, QR confirmation) is never discarded. 0 disables (legacy).
    max_mission_retries: int = 0
    mission_retries_used: int = 0
    mission_retry_reposition_forward_ms: int = 400
    # SCAN_QR view recovery had NO bound: an undecodable code (glare,
    # damage) kept the robot adjusting the viewing angle forever. After
    # this many recovery steps the scan is treated as a bounded failure and
    # routed into the mission retry above. 0 keeps the legacy unbounded
    # behavior.
    max_qr_view_recovery_steps: int = 0
    # QR view recovery translation ladder: every N lost-steps interleave a
    # bounded backward and a lateral probe so the recovery samples new
    # viewpoints instead of spinning in place forever. 0 keeps the legacy
    # spin-only behavior.
    qr_view_recovery_translate_every: int = 0
    qr_view_recovery_backward_ms: int = 300
    # Mission-retry wall-probe relocation. Heading estimates drift through
    # long mixed motion, so a gong-phase retry probes fresh front-wall
    # readings in four headings and drives toward the most open direction.
    retry_probe_step: int = -1
    retry_probe_walls: list = field(default_factory=list)
    retry_probe_extra_turns: int = 0
    max_label_orbit_steps: int = 36
    max_label_orbit_recoveries: int = 0
    pillar_recovery_full_turn_steps: int = 24
    max_ocr_failures: int = 4
    max_ocr_angle_recoveries: int = 0
    ocr_recovery_orbit_steps: int = 4
    ocr_recovery_orbit_remaining: int = 0
    max_pillar_approach_steps: int = 36
    max_gong_approach_steps: int = 40
    max_target_lost_frames: int = 6
    # Fine-align lost handling: hold (stop) for this many lost frames first
    # -- with a laggy camera pipeline a fresh frame is the cheapest recovery
    # -- then start bounded single-turn reacquire probes toward the side the
    # target was last seen on (still capped by max_target_lost_frames).
    fine_align_lost_hold_frames: int = 3
    fine_align_lost_probe_enabled: bool = True
    last_error: str | None = None

    @property
    def task_confirmed(self) -> bool:
        return self.target_gong_id is not None and self.action_key is not None and self.action_command is not None

    @property
    def ready_to_attack(self) -> bool:
        return self.task_confirmed and self.qr_confirmed and self.confirmed_gong_id == self.target_gong_id

    def set_task(self, target_gong_id: int, action_key: str, action_command: str) -> None:
        self.target_gong_id = target_gong_id
        self.action_key = action_key
        self.action_command = action_command
        self.voice_command_sent = False
        self.qr_confirmed = False
        self.confirmed_gong_id = None
        self.gong_candidate_anchor = None
        self.confirmed_gong_anchor = None
        self.gong_candidate_anchor_step = None
        self.gong_candidate_anchor_heading_deg = None
        self.confirmed_gong_anchor_step = None
        self.confirmed_gong_anchor_heading_deg = None
        self.excluded_gong_ids.clear()
        self.excluded_gong_anchors.clear()
        self.excluded_gong_anchor_meta.clear()
        self.wrong_gong_headings.clear()
        self.gong_search_steps = 0
        self.gong_approach_steps = 0
        self.gong_lost_frames = 0
        self.gong_last_offset_px = None
        self.gong_seen_frames = 0
        self.gong_reacquire_seen_frames = 0
        self.attack_stable_frames = 0
        self.qr_mismatch_suppress_steps = 0
        self.qr_mismatch_search_direction = "right"
        self.qr_mismatch_follow_search_direction = False
        self.pending_qr_reject_turn_command = None
        self.pending_qr_reject_forward_ms = 0
        self.pending_sibling_backoff_ms = 0
        self.pending_sibling_strafe_steps = 0
        self.sibling_strafe_direction = None
        self.post_mismatch_standoff_pending = False
        self.qr_view_recovery_steps = 0
        self.qr_view_clockwise = True
        self.label_lost_frames = 0
        self.pillar_last_offset_px = None
        self.label_orbit_steps = 0
        self.label_orbit_recoveries = 0
        self.label_orbit_clockwise = True
        self.label_ready_frames = 0
        self.label_gate_fail_streak = 0
        self.label_orbit_total_steps = 0
        self.sector_starved_steps = 0
        self.last_rejected_gong_id = None
        self.same_gong_reject_count = 0
        self.label_last_seen_step = None
        self.label_visible_streak = 0
        self.label_last_visible_streak = 0
        self.label_backstep_used = False
        self.label_backstep_last_step = None
        self.label_refine_pending_clockwise = None
        self.label_refine_flip_seen_frames = 0
        self.qr_too_close_backoffs = 0
        self.ocr_failures = 0
        self.ocr_angle_recoveries = 0
        self.ocr_recovery_orbit_remaining = 0
        self.last_qr_distance_mm = None
        self.last_qr_distance_step = None
        self.blind_commit_done = False
        self.last_error = None

    def confirm_qr(self, gong_id: int, anchor: tuple[float, float] | None = None) -> bool:
        self.confirmed_gong_id = gong_id
        self.qr_confirmed = self.target_gong_id == gong_id
        self.confirmed_gong_anchor = anchor if self.qr_confirmed else None
        self.gong_candidate_anchor = anchor if self.qr_confirmed else None
        if self.qr_confirmed:
            self._stamp_anchor("confirmed")
            self._stamp_anchor("candidate")
        else:
            self.confirmed_gong_anchor_step = None
            self.confirmed_gong_anchor_heading_deg = None
            self.gong_candidate_anchor_step = None
            self.gong_candidate_anchor_heading_deg = None
        self.qr_view_recovery_steps = 0
        if self.qr_confirmed:
            self.qr_mismatch_follow_search_direction = False
        if not self.qr_confirmed:
            self.excluded_gong_ids.add(gong_id)
            self.exclude_gong_anchor(anchor)
            self.record_wrong_gong_heading()
        return self.qr_confirmed

    def exclude_gong_anchor(self, anchor: tuple[float, float] | None) -> None:
        if anchor is None:
            return
        ax, ay = float(anchor[0]), float(anchor[1])
        radius_sq = max(1.0, float(self.gong_exclusion_radius_px) ** 2)
        for existing_x, existing_y in self.excluded_gong_anchors:
            if (existing_x - ax) ** 2 + (existing_y - ay) ** 2 <= radius_sq * 0.25:
                return
        self.excluded_gong_anchors.append((ax, ay))
        self.excluded_gong_anchor_meta.append((self.estimated_heading_deg, self.step_index))
        limit = max(1, int(self.max_excluded_gong_anchors))
        if len(self.excluded_gong_anchors) > limit:
            self.excluded_gong_anchors = self.excluded_gong_anchors[-limit:]
            self.excluded_gong_anchor_meta = self.excluded_gong_anchor_meta[-limit:]

    def _expire_stale_exclusion_anchors(self) -> None:
        """Pixel exclusion anchors lose their meaning as soon as the camera
        rotates away; the long-term wrong-gong memory is the heading-sector
        list, not these pixels. Keep the two lists in sync."""
        if not self.excluded_gong_anchors:
            return
        kept_anchors: list[tuple[float, float]] = []
        kept_meta: list[tuple[float, int]] = []
        meta = list(self.excluded_gong_anchor_meta)
        while len(meta) < len(self.excluded_gong_anchors):
            meta.insert(0, (self.estimated_heading_deg, self.step_index))
        max_age = max(1, int(self.anchor_max_age_steps))
        max_rot = max(1.0, float(self.anchor_max_rotation_deg))
        for anchor, (heading, step) in zip(self.excluded_gong_anchors, meta):
            if self.step_index - step > max_age:
                continue
            if abs(_norm_deg(self.estimated_heading_deg - heading)) > max_rot:
                continue
            kept_anchors.append(anchor)
            kept_meta.append((heading, step))
        self.excluded_gong_anchors = kept_anchors
        self.excluded_gong_anchor_meta = kept_meta

    def update_gong_candidate_anchor(self, anchor: tuple[float, float] | None) -> None:
        if anchor is not None:
            self.gong_candidate_anchor = anchor
            self._stamp_anchor("candidate")

    def clear_gong_candidate_anchor(self) -> None:
        self.gong_candidate_anchor = None
        self.gong_candidate_anchor_step = None
        self.gong_candidate_anchor_heading_deg = None

    def schedule_extra_settle_ms(self, ms: int) -> None:
        """Request extra decision-frame settle after the command just issued.

        Consumed once by the live-mission loop; the largest pending request
        wins if several branches schedule in the same step."""
        self.pending_extra_settle_ms = max(int(self.pending_extra_settle_ms), max(0, int(ms)))

    def consume_extra_settle_ms(self) -> int:
        ms = max(0, int(self.pending_extra_settle_ms))
        self.pending_extra_settle_ms = 0
        return ms

    def clear_gong_confirmation(self) -> None:
        self.qr_confirmed = False
        self.confirmed_gong_id = None
        self.gong_candidate_anchor = None
        self.confirmed_gong_anchor = None
        self.gong_candidate_anchor_step = None
        self.gong_candidate_anchor_heading_deg = None
        self.confirmed_gong_anchor_step = None
        self.confirmed_gong_anchor_heading_deg = None
        self.attack_stable_frames = 0
        self.gong_last_offset_px = None
        self.qr_view_recovery_steps = 0

    def update_confirmed_gong_anchor(self, anchor: tuple[float, float] | None) -> None:
        if self.qr_confirmed and anchor is not None:
            self.confirmed_gong_anchor = anchor
            self._stamp_anchor("confirmed")

    # --- Heading dead reckoning and anchor aging -------------------------

    def note_command(self, command: str | None) -> None:
        """Integrate the commanded rotation of one issued UART command."""
        if not command:
            return
        if command == "s90":
            self.estimated_heading_deg = _norm_deg(self.estimated_heading_deg + 90.0)
            return
        if command == "n90":
            self.estimated_heading_deg = _norm_deg(self.estimated_heading_deg - 90.0)
            return
        match = _TIMED_TURN_RE.fullmatch(command)
        if match:
            sign = 1.0 if match.group(1) == "cw" else -1.0
            self.estimated_heading_deg = _norm_deg(
                self.estimated_heading_deg + sign * int(match.group(2)) * max(0.0, float(self.turn_deg_per_ms))
            )
        # mv turn contributions are deliberately not integrated: the mv
        # turn-rate has no board calibration, and adding an unmeasured term
        # would corrupt the estimate used for sector exclusion.

    def begin_step(self) -> None:
        self.step_index += 1
        self._expire_stale_anchor("candidate")
        self._expire_stale_anchor("confirmed")
        self._expire_stale_exclusion_anchors()
        self._expire_wrong_gong_headings()

    def anchor_is_stale(self, kind: str) -> bool:
        step, heading = self._anchor_meta(kind)
        anchor = self.gong_candidate_anchor if kind == "candidate" else self.confirmed_gong_anchor
        if anchor is None:
            return False
        if step is None or heading is None:
            return True
        if self.anchor_max_age_steps > 0 and self.step_index - step > self.anchor_max_age_steps:
            return True
        if self.anchor_max_rotation_deg > 0:
            rotated = abs(_norm_deg(self.estimated_heading_deg - heading))
            if rotated > self.anchor_max_rotation_deg:
                return True
        return False

    def record_wrong_gong_heading(self) -> None:
        heading = _norm_deg(self.estimated_heading_deg)
        self.wrong_gong_headings.append((heading, self.step_index))
        limit = max(1, int(self.max_wrong_gong_headings))
        if len(self.wrong_gong_headings) > limit:
            self.wrong_gong_headings = self.wrong_gong_headings[-limit:]

    def bearing_distance_to_wrong_gong(self, offset_px: float) -> float:
        """Smallest absolute bearing distance to any rejected-gong heading;
        large when no memory exists."""
        if not self.wrong_gong_headings:
            return 360.0
        px_per_deg = max(1.0, float(self.pixels_per_degree))
        bearing = _norm_deg(self.estimated_heading_deg + float(offset_px) / px_per_deg)
        return min(abs(_norm_deg(bearing - heading)) for heading, _step in self.wrong_gong_headings)

    def bearing_is_near_wrong_gong(self, offset_px: float) -> bool:
        if not self.wrong_gong_headings:
            return False
        px_per_deg = max(1.0, float(self.pixels_per_degree))
        bearing = _norm_deg(self.estimated_heading_deg + float(offset_px) / px_per_deg)
        sector = max(0.0, float(self.wrong_gong_sector_deg))
        for heading, _step in self.wrong_gong_headings:
            if abs(_norm_deg(bearing - heading)) <= sector:
                return True
        return False

    def _expire_wrong_gong_headings(self) -> None:
        max_age = max(0, int(self.wrong_gong_heading_max_age_steps))
        if max_age <= 0:
            return
        self.wrong_gong_headings = [
            (heading, step) for heading, step in self.wrong_gong_headings if self.step_index - step <= max_age
        ]

    def _stamp_anchor(self, kind: str) -> None:
        if kind == "candidate":
            self.gong_candidate_anchor_step = self.step_index
            self.gong_candidate_anchor_heading_deg = self.estimated_heading_deg
        else:
            self.confirmed_gong_anchor_step = self.step_index
            self.confirmed_gong_anchor_heading_deg = self.estimated_heading_deg

    def _anchor_meta(self, kind: str) -> tuple[int | None, float | None]:
        if kind == "candidate":
            return self.gong_candidate_anchor_step, self.gong_candidate_anchor_heading_deg
        return self.confirmed_gong_anchor_step, self.confirmed_gong_anchor_heading_deg

    def _expire_stale_anchor(self, kind: str) -> None:
        if not self.anchor_is_stale(kind):
            return
        if kind == "candidate":
            self.clear_gong_candidate_anchor()
        else:
            # A stale confirmed anchor loses its pixel meaning but the QR
            # confirmation itself stays valid; reacquisition falls back to
            # the wide-radius confirmed-gong reacquire path.
            self.confirmed_gong_anchor = None
            self.confirmed_gong_anchor_step = None
            self.confirmed_gong_anchor_heading_deg = None


def _norm_deg(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped
