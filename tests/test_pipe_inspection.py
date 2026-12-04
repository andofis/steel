import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipe_inspection import PipeInspection, PipelineCoordinator


class FakeCameraService:
    def __init__(self, mode="idle", start_error=None):
        self.mode = mode
        self.start_error = start_error
        self.start_calls = 0
        self.stop_calls = 0

    def start_acquisition(self):
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error
        self.mode = "acquisition"
        return {"mode": self.mode}

    def stop_acquisition(self):
        self.stop_calls += 1
        self.mode = "idle"
        return {"mode": self.mode}


class PipeInspectionTest(unittest.TestCase):
    def test_requests_reenrollment_when_capture_phase_calibration_changes(self):
        holes = [{"center": [x, y], "contours": [], "area": 8, "score": .9}
                 for x, y in [(10, 30), (47, 85), (30, 190), (82, 417)]]
        source = {"width": 100, "height": 500, "pipe_id": "template"}
        sample = dict(source, pipe_id="new", phase_calibration_id="nominal-v2")
        detection = {"width": 100, "height": 500, "holes": holes}
        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json") as controller:
            with patch("pipe_inspection.segment_panorama", return_value=detection) as segment:
                controller.record_template("旧模板", b"png", source)
                controller.set_enabled(True)
                self.assertTrue(controller.submit(b"png", sample))
                result = controller.wait_result("new", timeout=15)
                self.assertEqual(result["status"], "review")
                self.assertIn("重新录入模板", result["reason"])
                self.assertEqual(segment.call_count, 1)
                controller.set_enabled(False)
                controller.record_template("新模板", b"png", sample)
                controller.set_enabled(True)
                self.assertTrue(controller.submit(b"png", dict(sample, pipe_id="next")))
                self.assertEqual(controller.wait_result("next", timeout=15)["status"], "pass")

    def test_enroll_enable_and_inspect_without_changing_the_capture(self):
        masks = [{"center": [x, y], "contours": [[[x - 2, y - 2], [x + 2, y - 2], [x + 2, y + 2]]],
                  "area": 8, "score": 0.9} for x, y in [(10, 30), (47, 85), (30, 190), (82, 417)]]
        source = {"width": 100, "height": 500, "pipe_id": "template-capture",
                  "panorama_seam": {"cut_x": 17}}
        sample = dict(source, pipe_id="line-capture")
        detection = {"width": 100, "height": 500, "backend": "cpu",
                     "holes": masks, "elapsed_ms": 25}
        with tempfile.TemporaryDirectory() as temp:
            index = Path(temp) / "templates.json"
            archive = Path(temp) / "line-capture"
            archive.mkdir()
            with PipeInspection(index) as controller:
                with self.assertRaisesRegex(RuntimeError, "模板"):
                    controller.set_enabled(True)
                self.assertFalse(controller.submit(b"png", sample, archive))
                with patch("pipe_inspection.segment_panorama", return_value=detection) as segment:
                    state = controller.record_template("合格样管", b"png", source)
                    self.assertEqual(len(state["templates"]), 1)
                    self.assertEqual(state["active_template"], state["templates"][0]["id"])
                    image_path = index.with_name("templates_images") / (state["active_template"] + ".png")
                    self.assertEqual(image_path.read_bytes(), b"png")
                    controller.set_enabled(True)
                    self.assertTrue(controller.submit(b"png", sample, archive))
                    result = controller.wait_result("line-capture", timeout=15)
                    self.assertEqual(result["pipe_id"], "line-capture")
                    self.assertEqual(result["status"], "pass")
                    self.assertEqual([item["kind"] for item in result["findings"]], ["ok"] * 4)
                    self.assertEqual(segment.call_args.args[2:4], ("cpu", 17))
                self.assertTrue((archive / "inspection.json").is_file())
            with PipeInspection(index) as restarted:
                state = restarted.state()
                self.assertFalse(state["enabled"])
                self.assertEqual(state["templates"][0]["name"], "合格样管")

    def test_inference_error_is_reported_for_the_right_pipe(self):
        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json") as controller:
            source = {"width": 100, "height": 500, "pipe_id": "old"}
            hole = {"center": [15, 25], "contours": [[[14, 24], [16, 24], [16, 26]]],
                    "area": 2, "score": 0.9}
            response = {"width": 100, "height": 500, "backend": "cpu", "holes": [hole], "elapsed_ms": 2}
            with patch("pipe_inspection.segment_panorama", side_effect=[response, RuntimeError("推理离线")]):
                controller.record_template("样管", b"png", source)
                controller.set_enabled(True)
                controller.submit(b"png", dict(source, pipe_id="new"))
                result = controller.wait_result("new", timeout=15)
                controller.submit(None, {"pipe_id": "incomplete", "failure_reason": "原图不完整"})
                failed_capture = controller.wait_result("incomplete")
            self.assertEqual(result["status"], "error")
            self.assertIn("推理离线", result["reason"])
            self.assertEqual(result["findings"], [])
            self.assertEqual(controller.wait_result("old")["status"], "template")
            self.assertEqual(failed_capture["status"], "error")
            self.assertEqual(failed_capture["reason"], "原图不完整")

    def test_template_view_and_delete_manage_index_and_image_files(self):
        hole = {"center": [15, 25], "contours": [[[14, 24], [16, 24], [16, 26]]],
                "area": 2, "score": 0.92}
        detection = {"width": 100, "height": 500, "backend": "cpu", "holes": [hole], "elapsed_ms": 4}
        with tempfile.TemporaryDirectory() as temp:
            index = Path(temp) / "templates.json"
            with PipeInspection(index) as controller:
                with patch("pipe_inspection.segment_panorama", return_value=detection):
                    s1 = controller.record_template("模板A", b"png-a", {"width": 100, "height": 500, "pipe_id": "pipe-a"})
                    id_a = s1["active_template"]
                    s2 = controller.record_template("模板B", b"png-b", {"width": 100, "height": 500, "pipe_id": "pipe-b"})
                    id_b = s2["active_template"]

                detail = controller.get_template(id_a)
                self.assertEqual(detail["name"], "模板A")
                self.assertEqual(detail["hole_count"], 1)
                self.assertTrue(detail["surface_image"])
                self.assertEqual(detail["holes"][0]["index"], 1)
                png_bytes, meta = controller.get_template_image(id_a)
                self.assertEqual(png_bytes, b"png-a")
                self.assertEqual(meta["width"], 100)

                controller.set_enabled(True)
                with self.assertRaisesRegex(RuntimeError, "停止流水线"):
                    controller.delete_template(id_b)
                controller.set_enabled(False)

                img_b = index.with_name("templates_images") / f"{id_b}.png"
                self.assertTrue(img_b.is_file())
                after = controller.delete_template(id_b)
                self.assertFalse(img_b.exists())
                self.assertEqual(after["active_template"], id_a)
                self.assertEqual([t["id"] for t in after["templates"]], [id_a])
                with self.assertRaises(ValueError):
                    controller.get_template(id_b)

                empty = controller.delete_template(id_a)
                self.assertEqual(empty["active_template"], "")
                self.assertEqual(empty["templates"], [])

    def test_pipeline_coordinator_starts_and_stops_acquisition_independently(self):
        hole = {"center": [15, 25], "contours": [[[14, 24], [16, 24], [16, 26]]],
                "area": 2, "score": 0.92}
        detection = {"width": 100, "height": 500, "backend": "cpu", "holes": [hole], "elapsed_ms": 4}
        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json") as controller:
            with patch("pipe_inspection.segment_panorama", return_value=detection):
                controller.record_template("模板1", b"png", {"width": 100, "height": 500, "pipe_id": "pipe-1"})

            # Auto-starts acquisition from idle, and stops it when disabling.
            service = FakeCameraService(mode="idle")
            coord = PipelineCoordinator(controller, service)
            state = coord.set_enabled(True)
            self.assertTrue(state["enabled"])
            self.assertEqual(service.mode, "acquisition")
            self.assertEqual(service.start_calls, 1)

            state = coord.set_enabled(False)
            self.assertFalse(state["enabled"])
            self.assertEqual(service.mode, "idle")
            self.assertEqual(service.stop_calls, 1)

            # Rolls back inspection state if camera acquisition fails to start.
            failing_service = FakeCameraService(mode="idle", start_error=RuntimeError("缺少 cam_90"))
            failing_coord = PipelineCoordinator(controller, failing_service)
            with self.assertRaisesRegex(RuntimeError, "缺少 cam_90"):
                failing_coord.set_enabled(True)
            self.assertFalse(controller.state()["enabled"])

            # Respects already-running external acquisition and does not stop it on disable.
            external_service = FakeCameraService(mode="acquisition")
            external_coord = PipelineCoordinator(controller, external_service)
            external_coord.set_enabled(True)
            self.assertEqual(external_service.start_calls, 0)
            external_coord.set_enabled(False)
            self.assertEqual(external_service.stop_calls, 0)
            self.assertEqual(external_service.mode, "acquisition")

    def test_history_listing_filtering_detail_image_and_path_safety(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            captures = root / "captures"
            captures.mkdir()

            def write_case(folder_name, inspection_data, *, png_bytes=None, captured_at=None):
                folder = captures / folder_name
                folder.mkdir()
                (folder / "inspection.json").write_text(
                    json.dumps(inspection_data, ensure_ascii=False), encoding="utf-8"
                )
                if png_bytes is not None:
                    (folder / "unwrapped.png").write_bytes(png_bytes)
                if captured_at is not None:
                    (folder / "capture.json").write_text(
                        json.dumps({"pipe_id": folder_name, "captured_at": captured_at}), encoding="utf-8"
                    )

            write_case(
                "pipe_20261128_100000_001",
                {
                    "pipe_id": "pipe_20261128_100000_001",
                    "status": "pass",
                    "template_id": "tmpl-old",
                    "template_name": "模板A",
                    "backend": "tensorrt",
                    "width": 100,
                    "height": 400,
                    "hole_count": 2,
                    "reason": "孔洞检测结果符合设定公差。",
                    "findings": [{"kind": "ok"}, {"kind": "ok"}],
                },
                png_bytes=b"PNG-A",
                captured_at="2026-11-28T10:00:00.001",
            )
            write_case(
                "pipe_20261129_120000_002",
                {
                    "pipe_id": "pipe_20261129_120000_002",
                    "status": "fail",
                    "template_id": "tmpl-old",
                    "template_name": "模板B",
                    "backend": "gpu",
                    "width": 100,
                    "height": 400,
                    "hole_count": 3,
                    "reason": "发现 1 处孔洞异常。",
                    "findings": [{"kind": "ok"}, {"kind": "ok"}, {"kind": "extra"}],
                },
                png_bytes=b"PNG-B",
                captured_at="2026-11-29T12:00:00.002",
            )
            write_case(
                "pipe_20261129_130000_003",
                {
                    "pipe_id": "pipe_20261129_130000_003",
                    "status": "error",
                    "template_id": "tmpl-old",
                    "template_name": "模板B",
                    "backend": "cpu",
                    "width": None,
                    "height": None,
                    "reason": "展开图生成失败",
                    "findings": [],
                },
                png_bytes=None,
                captured_at="2026-11-29T13:00:00.003",
            )
            # Corrupt inspection.json and folder without inspection.json should be skipped gracefully.
            bad_dir = captures / "pipe_corrupt"
            bad_dir.mkdir()
            (bad_dir / "inspection.json").write_text("{not-json", encoding="utf-8")
            (captures / "pipe_no_inspection").mkdir()

            with PipeInspection(root / "index.json") as controller:
                all_hist = controller.list_history(captures)
                self.assertEqual(all_hist["total"], 3)
                self.assertEqual(all_hist["filtered"], 3)
                self.assertEqual(
                    all_hist["counts"],
                    {"pass": 1, "fail": 1, "mismatch": 0, "review": 0, "error": 1},
                )
                # Sorted newest first
                self.assertEqual(
                    [item["pipe_id"] for item in all_hist["items"]],
                    [
                        "pipe_20261129_130000_003",
                        "pipe_20261129_120000_002",
                        "pipe_20261128_100000_001",
                    ],
                )
                self.assertFalse(all_hist["items"][0]["has_image"])
                self.assertTrue(all_hist["items"][1]["has_image"])
                self.assertEqual(all_hist["items"][1]["defect_count"], 1)
                self.assertEqual(all_hist["items"][1]["defect_counts"], {"extra": 1})
                self.assertFalse(all_hist["items"][1]["template_exists"])

                # Status filter & search query
                fail_only = controller.list_history(captures, status="fail")
                self.assertEqual(fail_only["total"], 3)
                self.assertEqual(fail_only["filtered"], 1)
                self.assertEqual(fail_only["items"][0]["pipe_id"], "pipe_20261129_120000_002")

                query_hit = controller.list_history(captures, query="模板a")
                self.assertEqual([item["pipe_id"] for item in query_hit["items"]], ["pipe_20261128_100000_001"])

                with self.assertRaises(ValueError):
                    controller.list_history(captures, status="invalid_status")

                # Detail & image retrieval
                detail = controller.get_history_detail(captures, "pipe_20261129_120000_002")
                self.assertEqual(detail["pipe_id"], "pipe_20261129_120000_002")
                self.assertTrue(detail["has_image"])
                self.assertEqual(detail["result"]["status"], "fail")
                self.assertEqual(len(detail["result"]["findings"]), 3)

                img_bytes, meta = controller.get_history_image(captures, "pipe_20261129_120000_002")
                self.assertEqual(img_bytes, b"PNG-B")
                self.assertEqual(meta["width"], 100)

                with self.assertRaises(FileNotFoundError):
                    controller.get_history_image(captures, "pipe_20261129_130000_003")

                # Path traversal must be rejected
                for bad_id in ("../captures", "..", ".", "a/b", "a\\b", ""):
                    with self.assertRaises(ValueError):
                        controller.get_history_detail(captures, bad_id)
                with self.assertRaises(FileNotFoundError):
                    controller.get_history_detail(captures, "does_not_exist")

                # Cache invalidates when unwrapped.png is later added
                (captures / "pipe_20261129_130000_003" / "unwrapped.png").write_bytes(b"PNG-LATE")
                refreshed = controller.list_history(captures, status="error")
                self.assertTrue(refreshed["items"][0]["has_image"])

    def test_history_review_count_and_safe_deletion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            captures = root / "captures"
            captures.mkdir()

            for name, status, findings in [
                (
                    "pipe_20261204_100000_001",
                    "review",
                    [
                        {"kind": "ok", "area": 500},
                        {"kind": "review", "suspect_kind": "extra", "area": 120, "low_confidence": True},
                        {"kind": "review", "suspect_kind": "ambiguous_ref"},
                    ],
                ),
                ("pipe_20261204_100100_002", "pass", [{"kind": "ok", "area": 500}]),
                ("pipe_20261204_100200_003", "fail", [{"kind": "extra", "area": 300}]),
            ]:
                folder = captures / name
                folder.mkdir()
                (folder / "inspection.json").write_text(
                    json.dumps({"pipe_id": name, "status": status, "findings": findings}, ensure_ascii=False),
                    encoding="utf-8",
                )
                (folder / "unwrapped.png").write_bytes(b"PNG")

            unrelated = captures / "问题展开"
            unrelated.mkdir()
            (unrelated / "keep.txt").write_text("keep", encoding="utf-8")

            with PipeInspection(root / "index.json") as controller:
                listed = controller.list_history(captures)
                review_item = next(it for it in listed["items"] if it["folder_name"] == "pipe_20261204_100000_001")
                self.assertEqual(review_item["ok_count"], 1)
                self.assertEqual(review_item["review_count"], 2)
                self.assertEqual(review_item["defect_count"], 0)
                self.assertEqual(review_item["hole_count"], 2)

                # Reject deleting unrelated folders without inspection.json and path traversal.
                with self.assertRaises(FileNotFoundError):
                    controller.delete_history(captures, "问题展开")
                self.assertTrue((unrelated / "keep.txt").is_file())
                for bad_id in ("../captures", "..", ".", "a/b", "a\\b", ""):
                    with self.assertRaises(ValueError):
                        controller.delete_history(captures, bad_id)

                # Reject deleting a record currently being saved or inspected.
                with self.assertRaisesRegex(RuntimeError, "正在保存"):
                    controller.delete_history(
                        captures, "pipe_20261204_100000_001", active_save_pipe_id="pipe_20261204_100000_001"
                    )
                controller._results["pipe_20261204_100000_001"] = {"status": "pending"}
                with self.assertRaisesRegex(RuntimeError, "正在检测"):
                    controller.delete_history(captures, "pipe_20261204_100000_001")
                controller._results["pipe_20261204_100000_001"] = {"status": "review"}

                # Single delete succeeds and cleans cache & in-memory result.
                removed = controller.delete_history(captures, "pipe_20261204_100000_001")
                self.assertEqual(removed["pipe_id"], "pipe_20261204_100000_001")
                self.assertFalse((captures / "pipe_20261204_100000_001").exists())
                self.assertNotIn("pipe_20261204_100000_001", controller._results)

                # Batch delete removes valid items and reports partial failures cleanly.
                outcome = controller.delete_history_batch(
                    captures,
                    ["pipe_20261204_100100_002", "pipe_20261204_100100_002", "does_not_exist"],
                )
                self.assertEqual([d["folder_name"] for d in outcome["deleted"]], ["pipe_20261204_100100_002"])
                self.assertEqual([f["folder_name"] for f in outcome["failed"]], ["does_not_exist"])
                self.assertFalse((captures / "pipe_20261204_100100_002").exists())

                remaining = controller.list_history(captures)
                self.assertEqual([it["folder_name"] for it in remaining["items"]], ["pipe_20261204_100200_003"])
                self.assertTrue((unrelated / "keep.txt").is_file())

    def test_submit_accepts_in_memory_image_before_png_encoding(self):
        import threading
        import numpy as np

        masks = [{"center": [x, y], "contours": [[[x - 2, y - 2], [x + 2, y - 2], [x + 2, y + 2]]],
                  "area": 8, "score": 0.9} for x, y in [(10, 30), (47, 85), (30, 190), (82, 417)]]
        source = {"width": 100, "height": 500, "pipe_id": "template-raw", "panorama_seam": {"cut_x": 12}}
        sample = dict(source, pipe_id="sample-raw")
        detection = {"width": 100, "height": 500, "backend": "cpu", "holes": masks, "elapsed_ms": 10}
        raw_img = np.zeros((500, 100), dtype=np.uint8)
        encode_done = threading.Event()
        encode_done.set()
        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json") as controller:
            with patch("pipe_inspection.segment_panorama", return_value=detection) as segment:
                controller.record_template("样管", b"png", source)
                controller.set_enabled(True)
                self.assertTrue(controller.submit(None, sample, image=raw_img, after_encode=encode_done))
                controller.wait_done("sample-raw", timeout=15)
                result = controller.wait_result("sample-raw", timeout=0)
                self.assertEqual(result["status"], "pass")
                self.assertIs(segment.call_args.kwargs.get("raw_image"), raw_img)

    def test_http_post_keepalive_retries_on_connection_aborted_and_stale_server_close(self):
        import socket
        import threading
        import time
        from pipe_inspection import _HTTP_CONNS, _http_post_keepalive

        # Part A: Reused keep-alive connection raising ConnectionAbortedError ([WinError 10053])
        # must be closed and retried on a fresh connection instead of failing the pipe.
        calls = []

        class FlakyConn:
            def __init__(self, host, port, timeout=None):
                self.host, self.port, self.timeout = host, port, timeout
                self.sock = None

            def connect(self):
                self.sock = None

            def request(self, method, target, body=None, headers=None):
                calls.append((method, target, len(calls)))
                if len(calls) == 2:
                    raise ConnectionAbortedError(10053, "Software caused connection abort")

            def getresponse(self):
                class Resp:
                    status = 200
                    will_close = False

                    def read(self, _limit=-1):
                        return b'{"ok":true}'

                return Resp()

            def close(self):
                pass

        key = ("127.0.0.1", 19876)
        _HTTP_CONNS.pop(key, None)
        try:
            with patch("pipe_inspection.http.client.HTTPConnection", FlakyConn):
                st1, raw1 = _http_post_keepalive("http://127.0.0.1:19876", "/v1/segment", b"abc", "image/png", 5.0)
                st2, raw2 = _http_post_keepalive("http://127.0.0.1:19876", "/v1/segment", b"def", "image/png", 5.0)
            self.assertEqual((st1, raw1), (200, b'{"ok":true}'))
            self.assertEqual((st2, raw2), (200, b'{"ok":true}'))
            self.assertEqual(len(calls), 3)  # req1 + failed reused req2 + retried fresh req2
        finally:
            _HTTP_CONNS.pop(key, None)

        # Part B: Real loopback server closing keep-alive sockets after each response with large body.
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(8)
        stop = threading.Event()

        def serve():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    conn.settimeout(2.0)
                    buf = b""
                    while b"\r\n\r\n" not in buf:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf += chunk
                    hdr, _, rest = buf.partition(b"\r\n\r\n")
                    cl = 0
                    for line in hdr.split(b"\r\n"):
                        if line.lower().startswith(b"content-length:"):
                            cl = int(line.split(b":", 1)[1].strip())
                    received = len(rest)
                    while received < cl:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        received += len(chunk)
                    body = b'{"ok":true}'
                    conn.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n".encode()
                        + body
                    )
                    time.sleep(0.01)
                finally:
                    conn.close()

        th = threading.Thread(target=serve, daemon=True)
        th.start()
        real_key = ("127.0.0.1", port)
        _HTTP_CONNS.pop(real_key, None)
        payload = bytes(1024 * 1024)
        try:
            for _ in range(8):
                status, raw = _http_post_keepalive(
                    f"http://127.0.0.1:{port}", "/v1/segment", payload, "application/octet-stream", 5.0
                )
                self.assertEqual((status, raw), (200, b'{"ok":true}'))
                time.sleep(0.03)  # Let server close the idle keep-alive socket before next call
        finally:
            stop.set()
            srv.close()
            th.join(timeout=2.0)
            entry = _HTTP_CONNS.pop(real_key, None)
            if entry is not None and entry[1][0] is not None:
                entry[1][0].close()

    def test_prewarm_calls_warmup_endpoint_and_handles_unsupported_silently(self):
        import threading

        hole = {"center": [15, 25], "contours": [[[14, 24], [16, 24], [16, 26]]], "area": 2, "score": 0.92}
        detection = {"width": 100, "height": 500, "backend": "tensorrt", "holes": [hole], "elapsed_ms": 4}
        called = threading.Event()
        paths = []

        def fake_post(url, path, body, ctype, timeout):
            paths.append(path)
            called.set()
            return 200, b'{"status":"ok"}'

        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json", url="http://127.0.0.1:19877") as controller:
            controller.configure(backend="tensorrt")
            with patch("pipe_inspection.segment_panorama", return_value=detection):
                controller.record_template("样管", b"png", {"width": 100, "height": 500, "pipe_id": "p1"})
            controller.set_enabled(True)
            with patch("pipe_inspection._http_post_keepalive", side_effect=fake_post):
                controller.prewarm()
                self.assertTrue(called.wait(timeout=3.0))
            self.assertEqual(paths, ["/v1/warmup?backend=tensorrt"])

    def test_mismatch_cross_template_detection_and_guidance(self):
        def make_holes(coords):
            return [
                {
                    "center": [x, y],
                    "contours": [[[x - 4, y - 4], [x + 4, y - 4], [x + 4, y + 4], [x - 4, y + 4]]],
                    "area": 64.0,
                    "score": 0.96,
                }
                for x, y in coords
            ]

        base4 = [(120, 400), (410, 1200), (760, 2600), (260, 4300)]
        tpl_a_holes = make_holes(base4 + [(640, 5800)])  # 5 holes (subset of tpl_c)
        tpl_b_holes = make_holes(base4 + [(890, 5100), (310, 6600)])  # 6 holes (shares 4 with tpl_c)
        tpl_c_holes = make_holes(base4 + [(640, 5800), (520, 6900)])  # 6 holes (superset of tpl_a)
        unknown_holes = make_holes([
            (90, 300), (210, 900), (530, 1450), (880, 2100),
            (150, 3400), (620, 4800), (940, 6100), (400, 7100),
        ])
        meta = {"width": 1152, "height": 7500, "phase_calibration_id": "auto-ring-v1"}

        def det(holes):
            return {"width": 1152, "height": 7500, "backend": "cpu", "holes": holes, "elapsed_ms": 5}

        with tempfile.TemporaryDirectory() as temp, PipeInspection(Path(temp) / "index.json") as controller:
            with patch("pipe_inspection.segment_panorama", side_effect=[det(tpl_a_holes), det(tpl_b_holes), det(tpl_c_holes)]):
                st_a = controller.record_template("模板A", b"png-a", dict(meta, pipe_id="ta"))
                id_a = st_a["active_template"]
                st_b = controller.record_template("模板B", b"png-b", dict(meta, pipe_id="tb"))
                id_b = st_b["active_template"]
                st_c = controller.record_template("模板C", b"png-c", dict(meta, pipe_id="tc"))
                id_c = st_c["active_template"]

            # 1) Active = B, send unknown 8-hole pipe -> mismatch (template_mismatch), action given
            controller.configure(active_template=id_b)
            controller.set_enabled(True)
            with patch("pipe_inspection.segment_panorama", return_value=det(unknown_holes)):
                controller.submit(b"png", dict(meta, pipe_id="p-unknown"))
                r_unknown = controller.wait_result("p-unknown", timeout=15)
            self.assertEqual(r_unknown["status"], "mismatch")
            self.assertEqual(r_unknown["reason_code"], "template_mismatch")
            self.assertNotIn("matched_template_name", r_unknown)
            self.assertIn("录入当前样管", r_unknown["action"])

            # 2) Active = B, send C (shares 4 base holes: 2 missing + 2 extra vs B) -> promoted to mismatch (wrong_template)
            with patch("pipe_inspection.segment_panorama", return_value=det(tpl_c_holes)):
                controller.submit(b"png", dict(meta, pipe_id="p-c-on-b"))
                r_c_on_b = controller.wait_result("p-c-on-b", timeout=15)
            self.assertEqual(r_c_on_b["status"], "mismatch")
            self.assertEqual(r_c_on_b["reason_code"], "wrong_template")
            self.assertEqual(r_c_on_b["matched_template_name"], "模板C")
            self.assertIn("模板「模板C」", r_c_on_b["action"])

            # 3) Active = A (5h), send C (6h superset: extra=1 vs A) -> promoted to mismatch (wrong_template)
            controller.set_enabled(False)
            controller.configure(active_template=id_a)
            controller.set_enabled(True)
            with patch("pipe_inspection.segment_panorama", return_value=det(tpl_c_holes)):
                controller.submit(b"png", dict(meta, pipe_id="p-c-on-a"))
                r_c_on_a = controller.wait_result("p-c-on-a", timeout=15)
            self.assertEqual(r_c_on_a["status"], "mismatch")
            self.assertEqual(r_c_on_a["reason_code"], "wrong_template")
            self.assertEqual(r_c_on_a["matched_template_name"], "模板C")

            # 4) Active = C (6h), send A (5h subset: missing=1, extra=0 vs C) -> stays fail to avoid masking missing hole,
            #    while action mentions matching template A.
            controller.set_enabled(False)
            controller.configure(active_template=id_c)
            controller.set_enabled(True)
            with patch("pipe_inspection.segment_panorama", return_value=det(tpl_a_holes)):
                controller.submit(b"png", dict(meta, pipe_id="p-a-on-c"))
                r_a_on_c = controller.wait_result("p-a-on-c", timeout=15)
            self.assertEqual(r_a_on_c["status"], "fail")
            self.assertEqual(r_a_on_c["reason_code"], "hole_defect")
            self.assertEqual(r_a_on_c["matched_template_name"], "模板A")
            self.assertIn("漏孔 1", r_a_on_c["action"])
            self.assertIn("模板「模板A」", r_a_on_c["action"])

            # 5) Pass produces no action field
            with patch("pipe_inspection.segment_panorama", return_value=det(tpl_c_holes)):
                controller.submit(b"png", dict(meta, pipe_id="p-pass"))
                r_pass = controller.wait_result("p-pass", timeout=15)
            self.assertEqual(r_pass["status"], "pass")
            self.assertNotIn("action", r_pass)

    def test_legacy_history_mismatch_normalization_guidance_and_streak(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            captures = root / "captures"
            captures.mkdir()

            def put(name, payload):
                folder = captures / name
                folder.mkdir()
                (folder / "inspection.json").write_text(
                    json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                )

            put("pipe_20261204_150000_001", {
                "pipe_id": "pipe_20261204_150000_001",
                "status": "pass",
                "reason": "孔洞检测结果符合设定公差。",
                "findings": [{"kind": "ok"}],
            })
            put("pipe_20261204_150100_002", {
                "pipe_id": "pipe_20261204_150100_002",
                "status": "review",
                "reason": "模板与当前展开图的相位标定不同，请使用当前标定重新录入模板",
                "findings": [],
            })
            put("pipe_20261204_150200_003", {
                "pipe_id": "pipe_20261204_150200_003",
                "status": "review",
                "reason": "能一致支持同一对齐位置的孔洞不足。",
                "findings": [{"kind": "review", "suspect_kind": "unaligned", "area": 4000, "score": 0.95}],
            })
            put("pipe_20261204_150300_004", {
                "pipe_id": "pipe_20261204_150300_004",
                "status": "review",
                "reason": "能一致支持同一对齐位置的孔洞不足。",
                "findings": [{"kind": "review", "suspect_kind": "unaligned", "area": 4100, "score": 0.96}],
            })

            with PipeInspection(root / "index.json") as controller:
                listed = controller.list_history(captures)
                self.assertEqual(
                    listed["counts"],
                    {"pass": 1, "fail": 0, "mismatch": 2, "review": 1, "error": 0},
                )
                self.assertEqual(listed["latest_mismatch_streak"], 2)
                self.assertEqual(
                    listed["latest_mismatch_folders"],
                    ["pipe_20261204_150300_004", "pipe_20261204_150200_003"],
                )

                # Streak stays accurate even when filtering to another status.
                rev_only = controller.list_history(captures, status="review")
                self.assertEqual(rev_only["filtered"], 1)
                self.assertEqual(rev_only["latest_mismatch_streak"], 2)
                self.assertIn("重新采集", rev_only["items"][0]["action"])

                mm_detail = controller.get_history_detail(captures, "pipe_20261204_150300_004")["result"]
                self.assertEqual(mm_detail["status"], "mismatch")
                self.assertEqual(mm_detail["reason_code"], "template_mismatch")
                self.assertTrue(mm_detail["action"])

                # Disk file remains untouched (read-time normalization only).
                on_disk = json.loads(
                    (captures / "pipe_20261204_150300_004" / "inspection.json").read_text(encoding="utf-8")
                )
                self.assertEqual(on_disk["status"], "review")

                pass_detail = controller.get_history_detail(captures, "pipe_20261204_150000_001")["result"]
                self.assertNotIn("action", pass_detail)
