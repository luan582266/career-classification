import io
import json
import unittest
from pathlib import Path

from app import ALL_FIELDS, app


def build_valid_profile(model: str = "id3") -> dict:
    return {
        "Khả năng tư duy logic": 5,
        "Năng lực tính toán và phân tích số liệu": 4,
        "Công nghệ": 5,
        "Sáng tạo": 3,
        "Giao tiếp": 3,
        "Tổ chức": 4,
        "Cẩn thận": 4,
        "Đồng cảm": 2,
        "RIASEC_R_Thuc_hanh": 4,
        "RIASEC_I_Nghien_cuu": 5,
        "RIASEC_A_Nghe_thuat": 2,
        "RIASEC_S_Xa_hoi": 2,
        "RIASEC_E_Thuyet_phuc": 2,
        "RIASEC_C_Quy_cu": 3,
        "Đối tượng công việc": "Phần mềm",
        "Môi trường": "Phân tích chuyên sâu",
        "model": model,
    }


class TestCareerClassificationAPI(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    # -------------------- 1. KIỂM THỬ GIAO DIỆN WEB --------------------
    def test_index_serves_all_three_screens(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("panel-survey", html)
        self.assertIn("panel-batch", html)
        self.assertIn("panel-reports", html)
        self.assertIn("f1-comparison-chart", html)

    # -------------------- 2. KIỂM THỬ /api/predict --------------------
    def test_predict_id3_success(self):
        payload = build_valid_profile(model="id3")
        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["prediction"], "N1")
        self.assertEqual(len(data["top_groups"]), 4)
        self.assertIn("rule", data["explanation"])
        self.assertIn("path", data["explanation"])

    def test_predict_naive_bayes_success(self):
        payload = build_valid_profile(model="naive_bayes")
        payload["Đối tượng công việc"] = "Học sinh - sinh viên"
        payload["Môi trường"] = "Tương tác - hợp tác"
        payload["Đồng cảm"] = 5
        payload["RIASEC_S_Xa_hoi"] = 5

        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["prediction"], "N4")
        self.assertIn("top_features", data["explanation"])
        self.assertGreater(len(data["explanation"]["top_features"]), 0)

    def test_predict_missing_field_returns_400(self):
        payload = build_valid_profile()
        del payload["Công nghệ"]
        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertIn("details", data)

    def test_predict_out_of_range_likert_returns_400(self):
        payload = build_valid_profile()
        payload["Sáng tạo"] = 9
        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 400)

    def test_predict_non_json_returns_400(self):
        res = self.client.post("/api/predict", data="not-json")
        self.assertEqual(res.status_code, 400)

    # -------------------- 3. KIỂM THỬ /api/batch-predict --------------------
    def test_batch_predict_csv_success(self):
        header = ",".join(ALL_FIELDS)
        row1 = "5,5,5,3,3,3,4,2,4,5,2,2,2,3,Phần mềm,Phân tích chuyên sâu"
        row2 = "3,2,2,3,5,4,4,5,2,3,3,5,3,3,Học sinh - sinh viên,Tương tác - hợp tác"
        csv_bytes = ("\ufeff" + "\n".join([header, row1, row2])).encode("utf-8")

        res = self.client.post(
            "/api/batch-predict",
            data={
                "file": (io.BytesIO(csv_bytes), "khao_sat_test.csv"),
                "model": "id3",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["total"], 2)
        self.assertEqual(data["results"][0]["top_group"], "N1")
        self.assertEqual(data["results"][1]["top_group"], "N4")

    def test_batch_predict_missing_columns_returns_400(self):
        csv_bytes = b"col_a,col_b\n1,2\n"
        res = self.client.post(
            "/api/batch-predict",
            data={"file": (io.BytesIO(csv_bytes), "invalid_cols.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("details", res.get_json())

    def test_batch_predict_wrong_extension_returns_400(self):
        res = self.client.post(
            "/api/batch-predict",
            data={"file": (io.BytesIO(b"hello"), "data.xlsx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

    def test_batch_predict_no_file_returns_400(self):
        res = self.client.post(
            "/api/batch-predict",
            data={},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

    # -------------------- 4. KIỂM THỬ /api/reports & FIGURES --------------------
    def test_api_reports_returns_metrics_and_figures(self):
        figures_dir = Path("reports/figures")
        figures_dir.mkdir(parents=True, exist_ok=True)
        temp_img = figures_dir / "pytest_cm_sample.png"
        png_header = b"\x89PNG\r\n\x1a\n"
        temp_img.write_bytes(png_header)

        try:
            res = self.client.get("/api/reports")
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["status"], "success")
            self.assertGreaterEqual(len(data["metrics"]), 2)
            self.assertIn("f1_score", data["metrics"][0])

            matched = [f for f in data["figures"] if f["name"] == "pytest_cm_sample.png"]
            self.assertEqual(len(matched), 1)

            img_res = self.client.get(matched[0]["url"])
            self.assertEqual(img_res.status_code, 200)
            self.assertEqual(img_res.data, png_header)
            img_res.close()
        finally:
            if temp_img.exists():
                temp_img.unlink()


if __name__ == "__main__":
    unittest.main()
