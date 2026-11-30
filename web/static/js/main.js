(function () {
    "use strict";

    const API_URL = "/api/predict";
    const BATCH_API_URL = "/api/batch-predict";
    const REPORTS_API_URL = "/api/reports";

    // =========================================================================
    // 1. KHAI BÁO 14 CÂU LIKERT / RIASEC & 2 CÂU PHÂN LOẠI
    // =========================================================================
    const NUMERIC_FIELDS = [
        "Khả năng tư duy logic",
        "Năng lực tính toán và phân tích số liệu",
        "Công nghệ",
        "Sáng tạo",
        "Giao tiếp",
        "Tổ chức",
        "Cẩn thận",
        "Đồng cảm",
        "RIASEC_R_Thuc_hanh",
        "RIASEC_I_Nghien_cuu",
        "RIASEC_A_Nghe_thuat",
        "RIASEC_S_Xa_hoi",
        "RIASEC_E_Thuyet_phuc",
        "RIASEC_C_Quy_cu"
    ];

    const CATEGORY_FIELDS = [
        "Đối tượng công việc",
        "Môi trường"
    ];

    const FEATURE_LABELS = {
        "Khả năng tư duy logic": "Tư duy logic",
        "Năng lực tính toán và phân tích số liệu": "Phân tích số liệu",
        "Công nghệ": "Công nghệ",
        "Sáng tạo": "Sáng tạo",
        "Giao tiếp": "Giao tiếp",
        "Tổ chức": "Tổ chức",
        "Cẩn thận": "Cẩn thận",
        "Đồng cảm": "Đồng cảm",
        "RIASEC_R_Thuc_hanh": "RIASEC - Thực hành",
        "RIASEC_I_Nghien_cuu": "RIASEC - Nghiên cứu",
        "RIASEC_A_Nghe_thuat": "RIASEC - Nghệ thuật",
        "RIASEC_S_Xa_hoi": "RIASEC - Xã hội",
        "RIASEC_E_Thuyet_phuc": "RIASEC - Thuyết phục",
        "RIASEC_C_Quy_cu": "RIASEC - Quy củ",
        "Đối tượng công việc": "Đối tượng công việc",
        "Môi trường": "Môi trường làm việc"
    };

    let isSubmitting = false;

    // State cho Màn hình 2 (Batch CSV & Phân trang)
    const batchState = {
        rows: [],
        selectedFile: null,
        sourceFilename: "ket_qua_du_doan",
        currentPage: 1,
        pageSize: 10,
        isUploading: false
    };

    // State cho Màn hình 3 (Báo cáo & Biểu đồ F1)
    const reportsState = {
        loaded: false,
        chartInstance: null
    };

    // =========================================================================
    // 2. CSS BỔ SUNG CHO TIẾN ĐỘ, DROPZONE & BÁO CÁO
    // =========================================================================
    function addClientStyles() {
        if (document.getElementById("career-api-styles")) {
            return;
        }

        const style = document.createElement("style");
        style.id = "career-api-styles";
        style.textContent = `
            .career-progress-box {
                margin-bottom: 20px;
                padding: 16px;
                background: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 12px;
            }
            .career-progress-heading {
                display: flex;
                justify-content: space-between;
                gap: 12px;
                margin-bottom: 10px;
                font-size: 14px;
            }
            .career-progress-track {
                height: 9px;
                background: #e5e7eb;
                border-radius: 20px;
                overflow: hidden;
            }
            .career-progress-fill {
                width: 0;
                height: 100%;
                background: linear-gradient(90deg, #2563eb, #10b981);
                border-radius: 20px;
                transition: width 0.3s ease;
            }
            .career-model-box {
                display: flex;
                align-items: center;
                flex-wrap: wrap;
                gap: 12px;
                margin-bottom: 18px;
            }
            .career-model-box select {
                padding: 10px 14px;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
            }
            .career-client-message {
                color: #dc2626;
                font-size: 14px;
                margin: 10px 0;
            }
            .career-explanation {
                margin-top: 20px;
                padding: 18px;
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
            }
            .career-rule {
                padding: 14px;
                margin: 10px 0;
                background: #ffffff;
                border-left: 4px solid #2563eb;
                border-radius: 8px;
                line-height: 1.6;
            }
            .career-feature-row {
                display: flex;
                justify-content: space-between;
                gap: 12px;
                padding: 10px 0;
                border-bottom: 1px solid #e5e7eb;
            }
            .career-positive {
                color: #047857;
                font-weight: bold;
            }
            .career-negative {
                color: #dc2626;
                font-weight: bold;
            }
            .career-loading {
                opacity: 0.7;
            }
            .dropzone.dropzone--dragover {
                border-color: #2563eb !important;
                background-color: #eff6ff !important;
            }
            .figure-card {
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                overflow: hidden;
                background: #ffffff;
                display: flex;
                flex-direction: column;
            }
            .figure-card-header {
                padding: 12px 16px;
                background: #f8fafc;
                border-bottom: 1px solid #e2e8f0;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 8px;
            }
            .figure-card-body {
                padding: 16px;
                display: flex;
                justify-content: center;
                align-items: center;
                background: #ffffff;
            }
            .figure-card-body img {
                max-width: 100%;
                max-height: 360px;
                object-fit: contain;
                border-radius: 6px;
            }
        `;
        document.head.appendChild(style);
    }

    function escapeHTML(value) {
        return String(value ?? "").replace(/[&<>"']/g, function (char) {
            return {
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;"
            }[char];
        });
    }

    // =========================================================================
    // 3. MÀN HÌNH 1: KHẢO SÁT CÁ NHÂN (/api/predict)
    // =========================================================================
    function findCategorySelect(fieldName) {
        const knownId = fieldName === "Đối tượng công việc"
            ? "select-work-object"
            : "select-environment";

        return document.getElementById(knownId) ||
            document.querySelector('select[name="' + CSS.escape(fieldName) + '"]');
    }

    function getAnsweredCount(form) {
        let count = 0;

        NUMERIC_FIELDS.forEach(function (field) {
            const checked = form.querySelector(
                'input[type="radio"][name="' + CSS.escape(field) + '"]:checked'
            );
            if (checked && [1, 2, 3, 4, 5].includes(Number(checked.value))) {
                count++;
            }
        });

        CATEGORY_FIELDS.forEach(function (field) {
            const select = findCategorySelect(field);
            if (select && select.value.trim() !== "") {
                count++;
            }
        });

        return count;
    }

    function updateProgress(form) {
        const count = getAnsweredCount(form);
        const percent = Math.round((count / 16) * 100);
        const fill = document.getElementById("career-progress-fill");
        const text = document.getElementById("career-progress-text");

        if (fill) fill.style.width = percent + "%";
        if (text) text.textContent = count + "/16 câu (" + percent + "%)";
        return count;
    }

    function validateSurvey(form) {
        const missing = [];

        NUMERIC_FIELDS.forEach(function (field) {
            const checked = form.querySelector(
                'input[type="radio"][name="' + CSS.escape(field) + '"]:checked'
            );
            if (!checked || ![1, 2, 3, 4, 5].includes(Number(checked.value))) {
                missing.push(field);
            }
        });

        CATEGORY_FIELDS.forEach(function (field) {
            const select = findCategorySelect(field);
            if (!select || !select.value.trim()) {
                missing.push(field);
            }
        });

        return missing;
    }

    function collectProfile(form) {
        const profile = {};

        NUMERIC_FIELDS.forEach(function (field) {
            const checked = form.querySelector(
                'input[type="radio"][name="' + CSS.escape(field) + '"]:checked'
            );
            profile[field] = Number(checked.value);
        });

        CATEGORY_FIELDS.forEach(function (field) {
            const select = findCategorySelect(field);
            profile[field] = select.value;
        });

        return profile;
    }

    function ensureClientControls(form) {
        addClientStyles();

        const questions = form.querySelector(".survey-questions") || form;

        if (!document.getElementById("career-progress-box")) {
            const progress = document.createElement("section");
            progress.id = "career-progress-box";
            progress.className = "career-progress-box";
            progress.innerHTML = `
                <div class="career-progress-heading">
                    <strong>Tiến độ khảo sát</strong>
                    <strong id="career-progress-text">0/16 câu (0%)</strong>
                </div>
                <div class="career-progress-track">
                    <div class="career-progress-fill" id="career-progress-fill"></div>
                </div>
            `;
            questions.prepend(progress);
        }

        if (!document.getElementById("career-model-select")) {
            const modelBox = document.createElement("div");
            modelBox.className = "career-model-box";
            modelBox.innerHTML = `
                <label for="career-model-select">Thuật toán dự đoán:</label>
                <select id="career-model-select">
                    <option value="id3">ID3 - Cây quyết định</option>
                    <option value="naive_bayes">Naive Bayes - Xác suất Bayes</option>
                </select>
            `;
            document.getElementById("career-progress-box").insertAdjacentElement("afterend", modelBox);
        }

        if (!document.getElementById("career-client-message")) {
            const message = document.createElement("p");
            message.id = "career-client-message";
            message.className = "career-client-message";
            message.setAttribute("role", "alert");
            document.querySelector(".career-model-box").insertAdjacentElement("afterend", message);
        }
    }

    function showMessage(message) {
        const element = document.getElementById("career-client-message");
        if (element) {
            element.textContent = message || "";
        }
    }

    function renderExplanation(result, model) {
        const container = document.getElementById("survey-result-content");
        if (!container) return;

        const old = document.getElementById("career-explanation");
        if (old) old.remove();

        const explanation = result.explanation || {};
        let body = "";

        if (model === "id3") {
            const path = Array.isArray(explanation.path) ? explanation.path : [];
            const conditions = path.map(function (step) {
                const label = FEATURE_LABELS[step.feature] || step.feature;
                return `<li><strong>${escapeHTML(label)}</strong>: ${escapeHTML(step.value)}</li>`;
            }).join("");

            body = `
                <div class="career-rule">
                    <strong>Luật quyết định IF - THEN</strong>
                    <p>${escapeHTML(explanation.rule || "Backend chưa trả về luật giải thích.")}</p>
                </div>
                ${path.length ? `<p><strong>Đường đi trong cây quyết định:</strong></p><ol>${conditions}</ol>` : ""}
            `;
        } else {
            const features = Array.isArray(explanation.top_features) ? explanation.top_features : [];
            const rows = features.map(function (item) {
                const value = Number(item.log_odds);
                const positive = value >= 0;
                const label = FEATURE_LABELS[item.feature] || item.feature;

                return `
                    <div class="career-feature-row">
                        <span>
                            ${escapeHTML(label)}
                            <small>(Giá trị: ${escapeHTML(item.value)})</small>
                        </span>
                        <span class="${positive ? "career-positive" : "career-negative"}">
                            ${positive ? "+" : ""}${Number.isFinite(value) ? value.toFixed(4) : "—"}
                        </span>
                    </div>
                `;
            }).join("");

            body = `
                <p>Naive Bayes phân tích xác suất dựa trên các đặc trưng đầu vào.</p>
                <p>Các đặc trưng đóng góp nổi bật:</p>
                ${rows || "<p>Không có dữ liệu giải thích.</p>"}
            `;
        }

        const section = document.createElement("section");
        section.id = "career-explanation";
        section.className = "career-explanation";
        section.innerHTML = `<h3>Vì sao hệ thống đưa ra kết quả này?</h3>${body}`;
        container.appendChild(section);
    }

    function adaptResultForExistingUI(apiResult, profile) {
        const groups = (apiResult.top_groups || []).map(function (item) {
            return {
                code: item.label,
                name: item.name,
                pct: Number(item.probability || 0) * 100
            };
        });

        let careers = [];
        if (window.CareerUI && typeof window.CareerUI.buildTop5Careers === "function") {
            careers = window.CareerUI.buildTop5Careers(groups, profile["Đối tượng công việc"]);
        }

        return {
            top_group: apiResult.prediction,
            group_probabilities: groups,
            top_careers: careers,
            work_object: profile["Đối tượng công việc"],
            environment: profile["Môi trường"]
        };
    }

    async function submitSurvey(form) {
        if (isSubmitting) return;

        const missing = validateSurvey(form);
        if (missing.length > 0) {
            showMessage("Bạn chưa hoàn thành " + missing.length + " mục: " + missing.join(", "));
            const first = missing[0];
            const target = form.querySelector(
                'input[name="' + CSS.escape(first) + '"], select[name="' + CSS.escape(first) + '"]'
            ) || findCategorySelect(first);

            if (target) {
                target.focus({ preventScroll: true });
                target.scrollIntoView({ behavior: "smooth", block: "center" });
            }
            return;
        }

        const profile = collectProfile(form);
        const modelSelect = document.getElementById("career-model-select");
        const model = modelSelect ? modelSelect.value : "id3";
        const payload = { ...profile, model: model };

        const submitButton = form.querySelector('button[type="submit"], input[type="submit"]');
        let originalText = "";

        if (submitButton) {
            originalText = submitButton.tagName === "INPUT" ? submitButton.value : submitButton.textContent;
            submitButton.disabled = true;
            if (submitButton.tagName === "INPUT") {
                submitButton.value = "Đang phân tích...";
            } else {
                submitButton.textContent = "Đang phân tích...";
            }
        }

        isSubmitting = true;
        form.classList.add("career-loading");
        showMessage("");

        try {
            const response = await fetch(API_URL, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (!response.ok) {
                const details = Array.isArray(data.details) ? data.details.join(" ") : data.details;
                throw new Error(details || data.error || "Dự đoán thất bại.");
            }

            const uiResult = adaptResultForExistingUI(data, profile);
            if (window.CareerUI && typeof window.CareerUI.renderSurveyResult === "function") {
                window.CareerUI.renderSurveyResult(uiResult);
            } else {
                throw new Error("Không tìm thấy CareerUI.renderSurveyResult.");
            }

            renderExplanation(data, model);
        } catch (error) {
            console.error("Career API Error:", error);
            showMessage(error.message || "Không thể kết nối đến Flask.");
        } finally {
            isSubmitting = false;
            form.classList.remove("career-loading");
            if (submitButton) {
                submitButton.disabled = false;
                if (submitButton.tagName === "INPUT") {
                    submitButton.value = originalText;
                } else {
                    submitButton.textContent = originalText;
                }
            }
        }
    }

    // =========================================================================
    // 4. MÀN HÌNH 2: KÉO THẢ CSV, PHÂN TRANG & XUẤT KẾT QUẢ CSV / JSON
    // =========================================================================
    function showBatchError(message) {
        const errorEl = document.getElementById("batch-error-msg");
        if (!errorEl) return;
        if (message) {
            errorEl.textContent = message;
            errorEl.removeAttribute("hidden");
        } else {
            errorEl.textContent = "";
            errorEl.setAttribute("hidden", "");
        }
    }

    function setSelectedCsvFile(file) {
        const fileNameEl = document.getElementById("selected-file-name");
        if (!file) return;

        if (!file.name.toLowerCase().endsWith(".csv")) {
            showBatchError("Định dạng tệp không hợp lệ. Vui lòng chọn tệp .CSV.");
            batchState.selectedFile = null;
            return;
        }

        showBatchError("");
        batchState.selectedFile = file;
        batchState.sourceFilename = file.name.replace(/\.csv$/i, "");
        if (fileNameEl) {
            const sizeKb = (file.size / 1024).toFixed(1);
            fileNameEl.textContent = `Đã chọn tệp: ${file.name} (${sizeKb} KB)`;
        }
        if (window.CareerUI && typeof window.CareerUI.resetBatchResult === "function") {
            window.CareerUI.resetBatchResult();
        }
    }

    function renderBatchPaginatedTable() {
        const tbody = document.getElementById("batch-result-tbody");
        const infoEl = document.getElementById("batch-pagination-info");
        const indicatorEl = document.getElementById("batch-page-indicator");
        const prevBtn = document.getElementById("btn-batch-prev");
        const nextBtn = document.getElementById("btn-batch-next");

        const total = batchState.rows.length;
        const totalPages = Math.max(1, Math.ceil(total / batchState.pageSize));
        if (batchState.currentPage > totalPages) {
            batchState.currentPage = totalPages;
        }

        const startIdx = (batchState.currentPage - 1) * batchState.pageSize;
        const endIdx = Math.min(startIdx + batchState.pageSize, total);
        const pageSlice = batchState.rows.slice(startIdx, endIdx);

        const shortNames = (window.CareerUI && window.CareerUI.SHORT_NAMES) || {
            N1: "Công nghệ - Kỹ thuật",
            N2: "Kinh doanh - Tài chính",
            N3: "Sáng tạo - Truyền thông",
            N4: "Giáo dục - Xã hội"
        };

        if (tbody) {
            tbody.innerHTML = pageSlice.map(function (r, idx) {
                const rowNum = r.row_index || (startIdx + idx + 1);
                const probMap = {};
                (r.group_probabilities || []).forEach(function (p) {
                    probMap[p.code] = p.pct;
                });

                const distHtml = ["N1", "N2", "N3", "N4"].map(function (g) {
                    const val = (probMap[g] || 0).toFixed(1);
                    const activeCls = g === r.top_group ? " mini-pct--top" : "";
                    return `<span class="mini-pct${activeCls}"><b>${g}:</b> ${val}%</span>`;
                }).join("");

                const careersHtml = (r.top_careers || []).slice(0, 5).map(function (c) {
                    const name = typeof c === "string" ? c : c.name;
                    return `<span class="career-chip-sm">${escapeHTML(name)}</span>`;
                }).join("");

                return `
                    <tr>
                        <td>${rowNum}</td>
                        <td>${escapeHTML(r.work_object || "")}</td>
                        <td>${escapeHTML(r.environment || "")}</td>
                        <td>
                            <span class="group-pill group-pill--${r.top_group.toLowerCase()}">${escapeHTML(r.top_group)}</span>
                            ${escapeHTML(shortNames[r.top_group] || "")}
                        </td>
                        <td><div class="mini-dist">${distHtml}</div></td>
                        <td><div class="career-chip-list">${careersHtml}</div></td>
                    </tr>
                `;
            }).join("");
        }

        if (infoEl) {
            infoEl.textContent = total === 0
                ? "Hiển thị 0 - 0 trên tổng số 0 hồ sơ"
                : `Hiển thị ${startIdx + 1} - ${endIdx} trên tổng số ${total} hồ sơ`;
        }
        if (indicatorEl) {
            indicatorEl.textContent = `Trang ${batchState.currentPage} / ${totalPages}`;
        }
        if (prevBtn) {
            prevBtn.disabled = batchState.currentPage <= 1;
        }
        if (nextBtn) {
            nextBtn.disabled = batchState.currentPage >= totalPages;
        }
    }

    function updateBatchKpisAndDisplay(rows) {
        batchState.rows = rows || [];
        batchState.currentPage = 1;

        const emptyEl = document.getElementById("batch-result-empty");
        const contentEl = document.getElementById("batch-result-content");
        const total = batchState.rows.length;

        const counts = { N1: 0, N2: 0, N3: 0, N4: 0 };
        batchState.rows.forEach(function (r) {
            if (counts[r.top_group] !== undefined) {
                counts[r.top_group] += 1;
            }
        });

        const totalEl = document.getElementById("batch-total-count");
        if (totalEl) totalEl.textContent = String(total);

        ["N1", "N2", "N3", "N4"].forEach(function (g) {
            const cEl = document.getElementById("batch-count-" + g.toLowerCase());
            const pEl = document.getElementById("batch-pct-" + g.toLowerCase());
            const pct = total > 0 ? (counts[g] / total) * 100 : 0;
            if (cEl) cEl.textContent = String(counts[g]);
            if (pEl) pEl.textContent = pct.toFixed(1) + "% tổng hồ sơ";
        });

        renderBatchPaginatedTable();

        if (emptyEl) emptyEl.setAttribute("hidden", "");
        if (contentEl) contentEl.removeAttribute("hidden");
    }

    async function submitBatchCsv(batchForm) {
        if (batchState.isUploading) return;

        const csvInput = document.getElementById("csv-file-input");
        const file = batchState.selectedFile || (csvInput && csvInput.files && csvInput.files[0]);

        if (!file) {
            showBatchError("Vui lòng kéo thả hoặc chọn một tệp CSV trước khi phân tích.");
            return;
        }

        const modelSelect = document.getElementById("batch-model-select");
        const model = modelSelect ? modelSelect.value : "id3";

        const runBtn = document.getElementById("btn-run-batch");
        const originalLabel = runBtn ? runBtn.textContent : "";

        batchState.isUploading = true;
        showBatchError("");
        if (runBtn) {
            runBtn.disabled = true;
            runBtn.textContent = "Đang xử lý tệp CSV...";
        }

        try {
            const formData = new FormData();
            formData.append("file", file);
            formData.append("model", model);

            const response = await fetch(BATCH_API_URL, {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            if (!response.ok || data.status !== "success") {
                const details = Array.isArray(data.details) ? data.details.join(" | ") : data.details;
                throw new Error(details ? `${data.error} (${details})` : (data.error || "Xử lý file CSV thất bại."));
            }

            const adaptedRows = (data.results || []).map(function (item) {
                const adapted = adaptResultForExistingUI(
                    {
                        prediction: item.top_group,
                        top_groups: item.top_groups
                    },
                    item.profile || {
                        "Đối tượng công việc": item.work_object,
                        "Môi trường": item.environment
                    }
                );
                return {
                    row_index: item.row_index,
                    profile: item.profile,
                    work_object: item.work_object,
                    environment: item.environment,
                    top_group: adapted.top_group,
                    group_name: item.group_name,
                    group_probabilities: adapted.group_probabilities,
                    top_careers: adapted.top_careers,
                    explanation: item.explanation
                };
            });

            updateBatchKpisAndDisplay(adaptedRows);

            if (Array.isArray(data.skipped_errors) && data.skipped_errors.length > 0) {
                showBatchError(`Đã phân tích ${adaptedRows.length} dòng hợp lệ. Bỏ qua ${data.skipped_errors.length} dòng lỗi định dạng.`);
            }
        } catch (err) {
            console.error("Batch Predict Error:", err);
            showBatchError(err.message || "Không thể kết nối đến máy chủ Flask.");
        } finally {
            batchState.isUploading = false;
            if (runBtn) {
                runBtn.disabled = false;
                runBtn.textContent = originalLabel;
            }
        }
    }

    function downloadBlob(blob, filename) {
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
    }

    function exportBatchToCsv() {
        if (!batchState.rows.length) return;
        const header = "STT,Đối tượng công việc,Môi trường,Nhóm nghề phù hợp,N1 (%),N2 (%),N3 (%),N4 (%),Top 5 nghề nghiệp gợi ý";
        const lines = batchState.rows.map(function (r, idx) {
            const map = {};
            (r.group_probabilities || []).forEach(function (p) {
                map[p.code] = p.pct.toFixed(1);
            });
            const careers = (r.top_careers || []).slice(0, 5).map(function (c) {
                return typeof c === "string" ? c : c.name;
            }).join(" | ");

            return [
                r.row_index || (idx + 1),
                `"${String(r.work_object || "").replace(/"/g, '""')}"`,
                `"${String(r.environment || "").replace(/"/g, '""')}"`,
                r.top_group,
                map.N1 || "0.0",
                map.N2 || "0.0",
                map.N3 || "0.0",
                map.N4 || "0.0",
                `"${careers.replace(/"/g, '""')}"`
            ].join(",");
        });

        const csvContent = "\uFEFF" + [header].concat(lines).join("\r\n");
        const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
        downloadBlob(blob, `${batchState.sourceFilename}_results.csv`);
    }

    function exportBatchToJson() {
        if (!batchState.rows.length) return;
        const exportPayload = batchState.rows.map(function (r) {
            return {
                stt: r.row_index,
                doi_tuong_cong_viec: r.work_object,
                moi_truong: r.environment,
                nhom_nghe_phu_hop: r.top_group,
                ten_nhom_nghe: r.group_name,
                ti_le_nhom_nghe: r.group_probabilities,
                top_5_nghe_nghiep: (r.top_careers || []).slice(0, 5).map(function (c) {
                    return typeof c === "string" ? c : c.name;
                }),
                giai_thich: r.explanation || null
            };
        });

        const blob = new Blob([JSON.stringify(exportPayload, null, 2)], {
            type: "application/json;charset=utf-8"
        });
        downloadBlob(blob, `${batchState.sourceFilename}_results.json`);
    }

    function downloadSampleCsv() {
        const allCols = NUMERIC_FIELDS.concat(CATEGORY_FIELDS);
        const presets = (window.CareerUI && window.CareerUI.PRESETS) || {
            N1: { scores: [5, 5, 5, 3, 3, 3, 4, 2, 4, 5, 2, 2, 2, 3], work: "Phần mềm", env: "Phân tích chuyên sâu" },
            N2: { scores: [4, 5, 3, 3, 4, 5, 5, 3, 2, 4, 2, 3, 5, 5], work: "Tài chính - số liệu", env: "Cạnh tranh - mục tiêu" },
            N3: { scores: [3, 2, 4, 5, 4, 3, 3, 4, 2, 3, 5, 3, 4, 2], work: "Sản phẩm số - Giao diện", env: "Linh hoạt - sáng tạo" },
            N4: { scores: [3, 2, 2, 3, 5, 4, 4, 5, 2, 3, 3, 5, 3, 3], work: "Học sinh - sinh viên", env: "Tương tác - hợp tác" }
        };

        const header = allCols.join(",");
        const sampleRows = ["N1", "N2", "N3", "N4", "N1", "N2", "N3", "N4", "N1", "N2", "N3", "N4"].map(function (k) {
            const p = presets[k];
            return p.scores.concat([p.work, p.env]).join(",");
        });

        const csvContent = "\uFEFF" + [header].concat(sampleRows).join("\r\n");
        const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
        downloadBlob(blob, "mau_khao_sat_nghe_nghiep.csv");
    }

    function initBatchTab() {
        const batchForm = document.getElementById("batch-form");
        const dropzone = document.getElementById("csv-dropzone");
        const csvInput = document.getElementById("csv-file-input");
        const sampleBtn = document.getElementById("btn-download-sample-csv");
        const exportCsvBtn = document.getElementById("btn-export-batch-csv");
        const exportJsonBtn = document.getElementById("btn-export-batch-json");
        const pageSizeSelect = document.getElementById("batch-page-size");
        const prevBtn = document.getElementById("btn-batch-prev");
        const nextBtn = document.getElementById("btn-batch-next");

        if (csvInput) {
            csvInput.addEventListener("change", function () {
                if (csvInput.files && csvInput.files.length > 0) {
                    setSelectedCsvFile(csvInput.files[0]);
                }
            });
        }

        if (dropzone) {
            ["dragenter", "dragover"].forEach(function (evt) {
                dropzone.addEventListener(evt, function (e) {
                    e.preventDefault();
                    e.stopPropagation();
                    dropzone.classList.add("dropzone--dragover");
                });
            });

            ["dragleave", "drop"].forEach(function (evt) {
                dropzone.addEventListener(evt, function (e) {
                    e.preventDefault();
                    e.stopPropagation();
                    dropzone.classList.remove("dropzone--dragover");
                });
            });

            dropzone.addEventListener("drop", function (e) {
                const files = e.dataTransfer && e.dataTransfer.files;
                if (files && files.length > 0) {
                    setSelectedCsvFile(files[0]);
                }
            });
        }

        if (sampleBtn) {
            sampleBtn.addEventListener("click", function (e) {
                e.preventDefault();
                e.stopImmediatePropagation();
                downloadSampleCsv();
            }, true);
        }

        if (batchForm) {
            batchForm.addEventListener("submit", function (e) {
                e.preventDefault();
                e.stopImmediatePropagation();
                submitBatchCsv(batchForm);
            }, true);
        }

        if (pageSizeSelect) {
            pageSizeSelect.addEventListener("change", function () {
                batchState.pageSize = Number(pageSizeSelect.value) || 10;
                batchState.currentPage = 1;
                renderBatchPaginatedTable();
            });
        }

        if (prevBtn) {
            prevBtn.addEventListener("click", function () {
                if (batchState.currentPage > 1) {
                    batchState.currentPage -= 1;
                    renderBatchPaginatedTable();
                }
            });
        }

        if (nextBtn) {
            nextBtn.addEventListener("click", function () {
                const totalPages = Math.ceil(batchState.rows.length / batchState.pageSize);
                if (batchState.currentPage < totalPages) {
                    batchState.currentPage += 1;
                    renderBatchPaginatedTable();
                }
            });
        }

        if (exportCsvBtn) {
            exportCsvBtn.addEventListener("click", function (e) {
                e.preventDefault();
                e.stopImmediatePropagation();
                exportBatchToCsv();
            }, true);
        }

        if (exportJsonBtn) {
            exportJsonBtn.addEventListener("click", function () {
                exportBatchToJson();
            });
        }
    }

    // =========================================================================
    // 5. MÀN HÌNH 3: BIỂU ĐỒ SO SÁNH F1 & MA TRẬN NHẦM LẪN (/api/reports)
    // =========================================================================
    function renderReportsMetrics(metrics) {
        const tbody = document.getElementById("reports-metrics-tbody");
        if (tbody) {
            tbody.innerHTML = metrics.map(function (m) {
                const fmt = function (v) {
                    return v !== undefined && v !== null ? Number(v).toFixed(4) : "—";
                };
                return `
                    <tr>
                        <td><strong>${escapeHTML(m.model)}</strong></td>
                        <td><span class="group-pill group-pill--n1">${fmt(m.f1_score)}</span></td>
                        <td>${fmt(m.precision)}</td>
                        <td>${fmt(m.recall)}</td>
                        <td>${fmt(m.accuracy)}</td>
                    </tr>
                `;
            }).join("");
        }

        const canvas = document.getElementById("f1-comparison-chart");
        if (!canvas || typeof window.Chart === "undefined") return;

        if (reportsState.chartInstance) {
            reportsState.chartInstance.destroy();
        }

        reportsState.chartInstance = new window.Chart(canvas, {
            type: "bar",
            data: {
                labels: metrics.map(function (m) { return m.model; }),
                datasets: [
                    {
                        label: "F1-Score",
                        data: metrics.map(function (m) { return Number(m.f1_score || 0); }),
                        backgroundColor: ["#2563eb", "#10b981", "#8b5cf6", "#f59e0b"],
                        borderRadius: 8,
                        maxBarThickness: 64
                    },
                    {
                        label: "Accuracy",
                        data: metrics.map(function (m) { return Number(m.accuracy || 0); }),
                        backgroundColor: ["#93c5fd", "#6ee7b7", "#c4b5fd", "#fcd34d"],
                        borderRadius: 8,
                        maxBarThickness: 64
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1.0,
                        ticks: { stepSize: 0.1 }
                    }
                },
                plugins: {
                    legend: { position: "top" }
                }
            }
        });
    }

    function renderReportsFigures(figures) {
        const grid = document.getElementById("reports-figures-grid");
        if (!grid) return;

        if (!figures || figures.length === 0) {
            grid.innerHTML = `
                <div style="padding: 24px; text-align: center; border: 1px dashed #cbd5e1; border-radius: 12px; background: #f8fafc; color: #475569;">
                    <p style="font-weight: 600; margin-bottom: 4px;">Chưa có hình ảnh trong thư mục <code>reports/figures/</code></p>
                    <p style="font-size: 13px;">Hãy lưu ảnh ma trận nhầm lẫn (.png, .jpg) vào <code>reports/figures/</code> rồi nhấn <strong>Làm mới báo cáo</strong>.</p>
                </div>
            `;
            return;
        }

        grid.innerHTML = figures.map(function (fig) {
            return `
                <figure class="figure-card">
                    <div class="figure-card-header">
                        <figcaption style="font-weight: 600; font-size: 14px; color: #0f172a;">
                            ${escapeHTML(fig.title)}
                        </figcaption>
                        <a href="${escapeHTML(fig.url)}" target="_blank" rel="noopener" style="font-size: 12px; color: #2563eb;">
                            Xem ảnh gốc
                        </a>
                    </div>
                    <div class="figure-card-body">
                        <img src="${escapeHTML(fig.url)}" alt="${escapeHTML(fig.title)}" loading="lazy">
                    </div>
                </figure>
            `;
        }).join("");
    }

    async function loadReports() {
        try {
            const response = await fetch(REPORTS_API_URL);
            const data = await response.json();
            if (!response.ok || data.status !== "success") {
                throw new Error(data.error || "Không thể tải dữ liệu báo cáo.");
            }
            reportsState.loaded = true;
            renderReportsMetrics(data.metrics || []);
            renderReportsFigures(data.figures || []);
        } catch (err) {
            console.error("Reports API Error:", err);
            const grid = document.getElementById("reports-figures-grid");
            if (grid) {
                grid.innerHTML = `<p style="color: #dc2626; font-size: 14px;">Lỗi tải báo cáo: ${escapeHTML(err.message)}</p>`;
            }
        }
    }

    function initReportsTab() {
        const refreshBtn = document.getElementById("btn-refresh-reports");
        if (refreshBtn) {
            refreshBtn.addEventListener("click", function () {
                loadReports();
            });
        }

        document.addEventListener("career:tab-changed", function (e) {
            if (e.detail && e.detail.tabId === "panel-reports" && !reportsState.loaded) {
                loadReports();
            }
        });
    }

    // =========================================================================
    // 6. KHỞI TẠO HỆ THỐNG
    // =========================================================================
    function init() {
        if (window.__CAREER_MAIN_JS_LOADED__) {
            return;
        }
        window.__CAREER_MAIN_JS_LOADED__ = true;
        window.__CAREER_API_ACTIVE__ = true;

        const form = document.getElementById("survey-form");
        if (form) {
            const oldModel = document.getElementById("survey-model-mode");
            if (oldModel) {
                oldModel.disabled = true;
            }

            ensureClientControls(form);
            updateProgress(form);

            form.addEventListener("change", function () {
                updateProgress(form);
                showMessage("");
            });

            form.addEventListener("submit", function (event) {
                event.preventDefault();
                event.stopImmediatePropagation();
                submitSurvey(form);
            }, true);
        }

        initBatchTab();
        initReportsTab();

        console.log("Career Classification main.js initialized (Screens 1, 2, 3).");
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
