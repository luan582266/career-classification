import io
import json
import unittest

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
    def test_index_serves_two_balanced_tabs_without_model_selector(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")
        self.assertIn("panel-survey", html)
        self.assertIn("panel-batch", html)
        self.assertNotIn("panel-reports", html)
        self.assertNotIn("batch-model-select", html)
        self.assertNotIn("select-model", html)
        self.assertIn('id="survey-result-content" hidden', html)
        self.assertIn('id="batch-result-content" hidden', html)

    # -------------------- 2. KIỂM THỬ /api/predict --------------------
    def test_predict_default_both_models_success(self):
        payload = build_valid_profile()
        del payload["model"]
        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["model"], "both")
        self.assertEqual(data["prediction"], "N1")
        self.assertEqual(len(data["top_groups"]), 4)
        self.assertEqual(len(data["top_careers"]), 5)
        self.assertIn("id3", data["models"])
        self.assertIn("naive_bayes", data["models"])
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
        payload = {
            "Khả năng tư duy logic": 3,
            "Năng lực tính toán và phân tích số liệu": 2,
            "Công nghệ": 2,
            "Sáng tạo": 3,
            "Giao tiếp": 5,
            "Tổ chức": 4,
            "Cẩn thận": 4,
            "Đồng cảm": 5,
            "RIASEC_R_Thuc_hanh": 2,
            "RIASEC_I_Nghien_cuu": 3,
            "RIASEC_A_Nghe_thuat": 3,
            "RIASEC_S_Xa_hoi": 5,
            "RIASEC_E_Thuyet_phuc": 3,
            "RIASEC_C_Quy_cu": 3,
            "Đối tượng công việc": "Học sinh - sinh viên",
            "Môi trường": "Tương tác - hợp tác",
            "model": "naive_bayes",
        }

        res = self.client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["prediction"], "N4")
        self.assertEqual(len(data["top_groups"]), 4)
        self.assertEqual(len(data["top_careers"]), 5)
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

    def test_batch_predict_over_8mb_returns_413(self):
        big = b"a" * (8 * 1024 * 1024 + 1024)
        res = self.client.post(
            "/api/batch-predict",
            data={"file": (io.BytesIO(big), "big.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 413)

    def test_batch_predict_no_file_returns_400(self):
        res = self.client.post(
            "/api/batch-predict",
            data={},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

    # -------------------- 3b. KIỂM THỬ /api/health & /api/template --------------------
    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("status", data)
        self.assertIn("models_loaded", data)

    def test_template_download_has_all_columns(self):
        res = self.client.get("/api/template")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/csv", res.mimetype)
        header = res.data.decode("utf-8-sig").splitlines()[0].split(",")
        self.assertEqual(header, list(ALL_FIELDS))
        res.close()

if __name__ == "__main__":
    unittest.main()
