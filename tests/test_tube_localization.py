import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from tube_unwrap.geometry import CameraCalibration, locate_body, project_contour, source_coordinates
from tube_unwrap_bridge import TubeUnwrapBridge


class TubeLocalizationTest(unittest.TestCase):
    def setUp(self):
        self.bridge = TubeUnwrapBridge()
        self.bridge.config["output_height"] = 240
        self.edges = ((613, 1010), (760, 1174), (743, 1130), (555, 953))
        self.frames = [np.full((2000, 1792), 40, dtype=np.uint8) for _ in self.edges]
        for frame, (left, right) in zip(self.frames, self.edges):
            frame[210:1700, left:right] = 130

    def unwrap(self):
        return self.bridge.process_packets({
            slot: SimpleNamespace(width=frame.shape[1], height=frame.shape[0], data=frame.tobytes())
            for slot, frame in enumerate(self.frames)
        })

    def test_unwraps_tube_when_edges_move_outside_calibrated_windows(self):
        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.image.shape, (240, 1536))
        self.assertAlmostEqual(result.bounds[0][0], self.edges[0][0], delta=2)
        self.assertAlmostEqual(result.bounds[2][1], self.edges[2][1], delta=2)

    def test_parallel_localization_preserves_pixels_bounds_and_camera_order(self):
        # Put distinct markings in the views so swapping healthy camera pairs cannot pass.
        for i, (frame, (left, right)) in enumerate(zip(self.frames, self.edges)):
            x, y = (left + right) // 2, 400 + i * 140
            frame[y:y + 22, x - 12:x + 12] = 5
        serial = self.unwrap()
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.bridge.localization_executor = pool
            parallel = self.unwrap()
        closed_pool = self.unwrap()  # A save already in flight during shutdown still completes.
        self.assertTrue(serial.ok, serial.message)
        self.assertGreater(serial.hole_count, 0)
        for result in (parallel, closed_pool):
            self.assertTrue(result.ok, result.message)
            self.assertEqual((result.bounds, result.hole_count), (serial.bounds, serial.hole_count))
            np.testing.assert_array_equal(result.image, serial.image)

    def test_parallel_failure_identifies_camera_in_second_pair(self):
        self.frames[2].fill(40)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.bridge.localization_executor = pool
            result = self.unwrap()
        self.assertFalse(result.ok)
        self.assertIn("Camera 3", result.message)

    def test_unwraps_a_tube_that_drifts_sideways_along_its_length(self):
        frame = self.frames[0]
        frame.fill(40)
        for row in range(210, 1700):
            shift = (row - 210) // 25
            frame[row, 613 + shift:1010 + shift] = 130

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)

    def test_recenters_on_the_full_tube_past_a_brighter_reflection(self):
        frame = self.frames[0]
        frame.fill(40)
        frame[210:1700, 783:1351] = 61
        frame[210:1700, 925:1005] = 188

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        self.assertAlmostEqual(result.bounds[0][0], 783, delta=3)
        self.assertAlmostEqual(result.bounds[0][1], 1351, delta=3)

    def test_rejects_interior_stripe_when_true_edge_exceeds_nominal_search_window(self):
        # Reproduces Bug 3A: tube right edge (1313) lies outside cam_1's nominal window
        # (1170 + 100 = 1270), while an interior specular/weld stripe sits inside [1070, 1270].
        frame = self.frames[1]
        frame.fill(90)
        frame[210:1700, 751:1313] = 135
        frame[210:1700, 1175:1220] = 185
        frame[210:1700, 1220:1245] = 115

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        self.assertAlmostEqual(result.bounds[1][0], 751, delta=5)
        self.assertAlmostEqual(result.bounds[1][1], 1313, delta=5)

    def test_vertical_bounds_ignore_thin_dark_interior_band_near_top_end(self):
        # Reproduces pipe_20261128_182518_512 cam_270: a thin dark ring/hole inside the
        # [3%, 25%] search band has a sharper 21-row recovery slope than the slightly
        # curved true tube end, fooling an unsigned diff(smooth) peak finder.
        frame = self.frames[3]
        frame.fill(105)
        for col in range(555, 953):
            # Mild ~24-row perspective end curvature spreads the 1-D row average edge.
            offset = round(24 * ((col - 754) / 199.0) ** 2)
            frame[210 + offset:1700, col] = 140
        # Thin dark circumferential marker band + hole inside the top 25% of the frame.
        frame[415:433, 555:953] = 20

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        self.assertAlmostEqual(result.bounds[3][2], 218, delta=25)
        self.assertAlmostEqual(result.bounds[3][3], 1700, delta=15)

    def test_reconciles_single_camera_vertical_bound_outlier_using_peer_span(self):
        # Even when a wide dark band inside [3%, 25%] overwhelms one camera's standalone
        # top-step search, the other three views' consensus tube length rescues it.
        frame = self.frames[3]
        frame.fill(105)
        frame[210:1700, 555:953] = 135
        frame[340:420, 555:953] = 5  # Wide 80-row dark band -> huge step up at y=420

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        self.assertAlmostEqual(result.bounds[3][2], 210, delta=15)
        self.assertAlmostEqual(result.bounds[3][3], 1700, delta=15)

    def test_preserves_vertical_bounds_when_frame_drops_change_camera_height(self):
        # Reproduces pipe_20261128_183948_094 (cam_90 shorter due to dropped frames)
        # and pipe_20261128_183759_594 (cam_180 taller while peers dropped frames).
        cases = (
            ("one_camera_shorter", (2560, 2048, 2560, 2560), (220, 220, 220, 220), (2060, 1548, 2060, 2060)),
            ("one_camera_taller", (2048, 2048, 2560, 2048), (220, 220, 220, 220), (1548, 1548, 2060, 1548)),
        )
        for label, heights, tops, bottoms in cases:
            with self.subTest(case=label):
                self.frames = []
                for height, top, bottom, (left, right) in zip(heights, tops, bottoms, self.edges):
                    bg = np.linspace(38, 44, height, dtype=np.float32)[:, None]
                    frame = np.broadcast_to(np.rint(bg).astype(np.uint8), (height, 1792)).copy()
                    frame[top:bottom, left:right] = 135
                    # Mild interior mark inside the tube so a wrong reconciliation search
                    # finds a non-zero step if it ignores height mismatch or step strength.
                    frame[bottom - 260:bottom - 220, left:right] = 120
                    self.frames.append(frame)

                result = self.unwrap()

                self.assertTrue(result.ok, result.message)
                for slot, (expected_top, expected_bottom) in enumerate(zip(tops, bottoms)):
                    self.assertAlmostEqual(result.bounds[slot][2], expected_top, delta=15)
                    self.assertAlmostEqual(result.bounds[slot][3], expected_bottom, delta=15)

    def test_unwraps_a_low_contrast_tube_within_or_outside_calibrated_windows(self):
        frame = self.frames[0]
        for left, right in ((507, 997), (613, 1010)):
            with self.subTest(left=left, right=right):
                frame.fill(40)
                frame[210:1700, left:right] = 54

                result = self.unwrap()

                self.assertTrue(result.ok, result.message)
                self.assertAlmostEqual(result.bounds[0][0], left, delta=2)
                self.assertAlmostEqual(result.bounds[0][1], right, delta=2)
                self.assertEqual(int(np.median(result.image[:, :100])), 54)

    def test_side_edge_follows_the_tube_past_a_strong_internal_stripe(self):
        frame = np.full((2000, 820), 40, dtype=np.uint8)
        frame[210:1700, 230:650] = 60
        frame[720:1050, 580:620] = 5

        right = locate_body(frame, CameraCalibration(230, 650, 210, 1700, 0, search_x=100))
        left = locate_body(frame[:, ::-1], CameraCalibration(170, 590, 210, 1700, 0, search_x=100))

        np.testing.assert_allclose(right.right[820:950], 649, atol=2)
        np.testing.assert_allclose(left.left[820:950], 170, atol=2)

    def test_side_edge_recovers_a_long_weak_edge_and_preserves_a_real_notch(self):
        frame = np.full((5600, 820), 40, dtype=np.uint8)
        calibration = CameraCalibration(230, 650, 210, 5350, 0, search_x=100)
        for tube, outer, inner, expected_right in ((60, 50, 5, 649), (60, 40, 40, 579), (80, 50, 50, 579)):
            with self.subTest(tube=tube, outer=outer, inner=inner):
                frame[210:5350, 230:650] = tube
                frame[2200:2800, 580:650] = outer
                frame[2200:2800, 580:610] = inner

                body = locate_body(frame, calibration)

                np.testing.assert_allclose(body.right[2330:2670], expected_right, atol=2)

    def test_side_edge_recovers_a_sustained_small_inward_shift(self):
        frame = np.full((5600, 820), 40, dtype=np.uint8)
        frame[210:5350, 230:650] = 60
        frame[2200:2800, 632:642] = 5

        body = locate_body(frame, CameraCalibration(230, 650, 210, 5350, 0, search_x=100))

        np.testing.assert_allclose(body.right[2330:2670], 649, atol=2)

    def test_side_edge_bridges_a_short_gap_between_verified_samples(self):
        frame = np.full((2000, 820), 40, dtype=np.uint8)
        frame[210:1700, 230:650] = 60
        frame[720:1050, 580:620] = 5
        frame[875:888, 635:650] = 40

        body = locate_body(frame, CameraCalibration(230, 650, 210, 1700, 0, search_x=100))

        np.testing.assert_allclose(body.right[865:898], 649, atol=2)

    def test_projection_keeps_scale_and_pipe_motion_through_a_one_sided_width_drop(self):
        frame = np.full((2600, 820), 40, dtype=np.uint8)
        for row in range(210, 2350):
            shift = (row - 210) // 75
            right = 610 if 820 <= row < 960 else 650
            frame[row, 230 + shift:right + shift] = 100
        calibration = CameraCalibration(230, 650, 210, 2350, 500, search_x=100)
        body = locate_body(frame, calibration)
        trim = 5.0
        rows = np.array([700, 890, 1150])
        fractions = (rows - body.top - trim) / (body.bottom - body.top - 2 * trim)

        map_x, map_y = source_coordinates(body, calibration, np.array([0.0, 0.6]), fractions, trim)
        contour, _ = project_contour(np.column_stack((map_x[:, 0], map_y[:, 0])),
                                     body, calibration, 1536, 10000, trim)

        self.assertLess(body.right[890] - body.left[890], 390)
        np.testing.assert_allclose(map_x[:, 0], 439.5 + (rows - 210) // 75, atol=2)
        np.testing.assert_allclose(map_x[:, 1] - map_x[:, 0], 126, atol=2)
        np.testing.assert_allclose(contour[:, 0], 500, atol=0.1)

    def test_side_edge_restores_short_shoulder_inward_jump_from_interior_glare(self):
        # Reproduces pipe_20261129_151058_797 cam_180: steady outer silhouette (~53 grad)
        # while a short (<64-row) interior specular glare 18 px inward (<24 px) spikes
        # persistent.max*0.44 above the true outer edge, bypassing both jump>=24 and min_rows>=64.
        frame = np.full((3000, 900), 65, dtype=np.uint8)
        frame[200:2800, 180:752] = 84  # steady outer silhouette edge at x=751 (~53 Sobel grad)
        # 50-row bright interior glare ending at x=733 (18 px inward from true edge 751)
        frame[1350:1400, 695:733] = 245

        body = locate_body(frame, CameraCalibration(180, 752, 200, 2800, 0, search_x=60))

        np.testing.assert_allclose(body.right[1280:1480], 751.0, atol=1.5)

    def test_projection_stabilizes_sub_two_percent_one_sided_width_dip(self):
        # A 9-px (~1.6% of 572-px width) single-sided edge indentation falls below a 2%
        # threshold yet bends unwrapped features near the camera edge unless stabilized.
        frame = np.full((3200, 900), 40, dtype=np.uint8)
        for row in range(210, 2950):
            shift = (row - 210) // 110
            right = 743 if 1400 <= row < 1640 else 752
            frame[row, 180 + shift:right + shift] = 100
        calibration = CameraCalibration(180, 752, 210, 2950, 500, search_x=80)
        body = locate_body(frame, calibration)
        trim = 5.0
        rows = np.array([1000, 1520, 2000])
        fractions = (rows - body.top - trim) / (body.bottom - body.top - 2 * trim)

        map_x, _ = source_coordinates(body, calibration, np.array([0.0, 0.62]), fractions, trim)

        expected_center = 465.5 + (rows - 210) // 110
        expected_right_sample = expected_center + 0.62 * 286.0
        np.testing.assert_allclose(map_x[:, 0], expected_center, atol=1.5)
        np.testing.assert_allclose(map_x[:, 1], expected_right_sample, atol=1.5)

    def test_projection_center_prior_resists_long_one_sided_dropout(self):
        # Reproduces Template 1 cam_0: a long (~650 row) 45-px single-sided dropout must
        # not contaminate expected_center and drag the projected centerline off-axis.
        frame = np.full((6000, 900), 40, dtype=np.uint8)
        frame[200:5800, 180:752] = 100
        frame[1200:1850, 707:752] = 40  # 45-px long single-sided dropout
        calibration = CameraCalibration(180, 752, 200, 5800, 500, search_x=80)
        body = locate_body(frame, calibration)
        trim = 5.0
        rows = np.array([800, 1350, 1525, 1700, 2400])
        fractions = (rows - body.top - trim) / (body.bottom - body.top - 2 * trim)

        map_x, _ = source_coordinates(body, calibration, np.array([0.0]), fractions, trim)

        np.testing.assert_allclose(map_x[:, 0], 465.5, atol=2.0)

    def test_refuses_to_unwrap_when_one_camera_lacks_a_complete_tube(self):
        cases = (
            (),
            ((slice(210, 1700), slice(None)),),
            ((slice(210, 1700), slice(620, None)),),
            ((slice(210, 600), slice(620, 1020)), (slice(1200, 1700), slice(620, 1020))),
        )
        for regions in cases:
            with self.subTest(regions=regions):
                self.frames[0].fill(40)
                for region in regions:
                    self.frames[0][region] = 130

                result = self.unwrap()

                self.assertEqual(result.status, "review")
                self.assertIsNone(result.image)

    def test_morph_open_1d_matches_opencv_bit_exactly(self):
        import cv2
        from tube_unwrap.geometry import _morph_open_1d

        rng = np.random.default_rng(123)
        for length in (301, 2048):
            signal = rng.uniform(-50, 500, size=length).astype(np.float32)
            for radius in (5, 150, max(300, length // 12)):
                if length <= 2 * radius:
                    continue
                expected = cv2.morphologyEx(
                    signal[None, :], cv2.MORPH_OPEN, np.ones((1, 2 * radius + 1), dtype=np.uint8),
                ).ravel()
                actual = _morph_open_1d(signal, radius)
                np.testing.assert_array_equal(actual, expected)

    def test_vertical_bounds_detects_tube_end_past_985_percent_and_near_bottom_edge(self):
        # Reproduces pipe_20261203_200006_969 (待复核) and pipe_20261203_200330_043
        # (待复核：相对于模板少了一个孔): with height=4000, int(h*0.985)=3940 leaves a blind
        # zone at the bottom, causing cameras whose true tube end lies at 3955..3972
        # to miss the real end and jump to interior dark bands/holes.
        height = 4000
        tops = (505, 470, 505, 522)
        bottoms = (3955, 3920, 3955, 3972)  # cam 0,2 past 98.5%; cam 3 also closer than search_y=75
        self.frames = []
        for slot, (top, bottom, (left, right)) in enumerate(zip(tops, bottoms, self.edges)):
            frame = np.full((height, 1792), 45, dtype=np.uint8)
            frame[top:bottom, left:right] = 135
            # Interior dark mark inside [70%, 98.5%] that fools the search when the true end is excluded.
            frame[3100:3180, left:right] = 75
            self.frames.append(frame)

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        for slot, (expected_top, expected_bottom) in enumerate(zip(tops, bottoms)):
            self.assertAlmostEqual(result.bounds[slot][2], expected_top, delta=15)
            self.assertAlmostEqual(result.bounds[slot][3], expected_bottom, delta=15)

    def test_reconciles_two_camera_vertical_bound_outliers_using_longer_peer_pair(self):
        # Even when TWO cameras simultaneously suffer strong interior dark bands that beat
        # their standalone end step, two agreeing same-height peers with a longer valid span
        # rescue both outliers.
        for slot in (0, 2):
            left, right = self.edges[slot]
            self.frames[slot].fill(105)
            self.frames[slot][210:1700, left:right] = 135
            self.frames[slot][1420:1500, left:right] = 5  # huge downward step at y=1420

        result = self.unwrap()

        self.assertTrue(result.ok, result.message)
        for slot in range(4):
            self.assertAlmostEqual(result.bounds[slot][2], 210, delta=15)
            self.assertAlmostEqual(result.bounds[slot][3], 1700, delta=15)
