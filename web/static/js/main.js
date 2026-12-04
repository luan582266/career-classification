(function () {
    "use strict";

    const API_URL = "/api/predict";
    const BATCH_API_URL = "/api/batch-predict";
    const DEFAULT_MODEL = "both"; // Mặc định luôn sử dụng đồng thời cả 2 thuật toán (ID3 & Naive Bayes)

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

    let isSubmitting = false;

    // State cho Tab 2 (Batch CSV & Phân trang)
    const batchState = {
        rows: [],
        selectedFile: null,
        sourceFilename: "ket_qua_du_doan",
        currentPage: 1,
        pageSize: 10,
        isUploading: false
    };

    // =========================================================================
    // 2. CSS BỔ SUNG CHO THANH TIẾN ĐỘ & THÔNG BÁO LỖI
    // =========================================================================
    function addClientStyles() {
        if (document.getElementById("career-api-styles")) {
            return;
        }

        const style = document.createElement("style");
        style.id = "career-api-styles";
        style.textContent = `
            .career-client-message {
                color: #b91c1c;
                background: #fef2f2;
                border: 1px solid #fecaca;
                border-radius: 10px;
                padding: 10px 14px;
                font-size: 13.5px;
                font-weight: 600;
                margin: 0 0 14px 0;
            }
            .career-client-message:empty {
                display: none;
            }
            .career-loading {
                opacity: 0.75;
            }
        `;
        document.head.appendChild(style);
    }

    async function parseApiJson(response) {
        const rawText = await response.text();
        if (!rawText || !rawText.trim()) {
            if (response.status === 404 || response.status === 405) {
                throw new Error(
                    "Chưa kết nối được máy chủ Flask (có thể bạn đang mở qua Live Server/file tĩnh). " +
                    "Hãy chạy lệnh 'python app.py' và mở địa chỉ http://127.0.0.1:5000."
                );
            }
            throw new Error(`Máy chủ trả về phản hồi rỗng (HTTP ${response.status}).`);
        }
        try {
            return JSON.parse(rawText);
        } catch (_err) {
            if (response.status === 404 || response.status === 405) {
                throw new Error(
                    "Chưa kết nối được máy chủ Flask (có thể bạn đang mở qua Live Server/file tĩnh). " +
                    "Hãy chạy lệnh 'python app.py' và mở địa chỉ http://127.0.0.1:5000."
                );
            }
            throw new Error(`Phản hồi từ máy chủ không đúng định dạng JSON (HTTP ${response.status}).`);
        }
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
    // 3. TAB 1: KHẢO SÁT TRẮC NGHIỆM CÁ NHÂN (/api/predict)
    // =========================================================================
    function findCategorySelect(fieldName) {
        const knownId = fieldName === "Đối tượng công việc"
            ? "select-work-object"
            : "select-environment";

        return document.getElementById(knownId) ||
            document.querySelector('select[name="' + CSS.escape(fieldName) + '"]');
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

        if (!document.getElementById("career-client-message")) {
            const message = document.createElement("p");
            message.id = "career-client-message";
            message.className = "career-client-message";
            message.setAttribute("role", "alert");
            questions.prepend(message);
        }
    }

    function showMessage(message) {
        const element = document.getElementById("career-client-message");
        if (element) {
            element.textContent = message || "";
        }
    }

    function adaptResultForExistingUI(apiResult, profile) {
        const groups = (apiResult.top_groups || []).map(function (item) {
            return {
                code: item.label,
                name: item.name,
                pct: Number(item.probability || 0) * 100
            };
        });

        let careers = Array.isArray(apiResult.top_careers) && apiResult.top_careers.length > 0
            ? apiResult.top_careers
            : [];

        if (careers.length === 0 && window.CareerUI && typeof window.CareerUI.buildTop5Careers === "function") {
            careers = window.CareerUI.buildTop5Careers(groups, profile["Đối tượng công việc"]);
        }

        return {
            top_group: apiResult.prediction,
            group_probabilities: groups,
            top_careers: careers.slice(0, 5),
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
        // Luôn sử dụng mặc định cả 2 thuật toán (id3 + naive_bayes) ở tầng ngầm
        const payload = { ...profile, model: DEFAULT_MODEL };

        const submitButton = form.querySelector('button[type="submit"], input[type="submit"]');
        let originalHtml = "";

        if (submitButton) {
            originalHtml = submitButton.tagName === "INPUT" ? submitButton.value : submitButton.innerHTML;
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

            const data = await parseApiJson(response);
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
        } catch (error) {
            console.error("Career API Error:", error);
            const isNetworkErr = error instanceof TypeError || /failed to fetch/i.test(error && error.message || "");
            showMessage(
                isNetworkErr
                    ? "Không thể kết nối tới máy chủ Flask (có thể 'python app.py' đã dừng hoặc IP mạng bị chặn). Hãy chạy 'python app.py' trong terminal và truy cập http://127.0.0.1:5000."
                    : (error.message || "Không thể kết nối đến máy chủ phân tích.")
            );
        } finally {
            isSubmitting = false;
            form.classList.remove("career-loading");
            if (submitButton) {
                submitButton.disabled = false;
                if (submitButton.tagName === "INPUT") {
                    submitButton.value = originalHtml;
                } else {
                    submitButton.innerHTML = originalHtml;
                }
            }
        }
    }

    // =========================================================================
    // 4. TAB 2: KÉO THẢ CSV, PHÂN TRANG & XUẤT KẾT QUẢ CSV / JSON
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

    async function submitBatchCsv() {
        if (batchState.isUploading) return;

        const csvInput = document.getElementById("csv-file-input");
        const file = batchState.selectedFile || (csvInput && csvInput.files && csvInput.files[0]);

        if (!file) {
            showBatchError("Vui lòng kéo thả hoặc chọn một tệp CSV trước khi phân tích.");
            return;
        }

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
            // Luôn gửi chế độ kết hợp cả 2 thuật toán ở tầng ngầm
            formData.append("model", DEFAULT_MODEL);

            const response = await fetch(BATCH_API_URL, {
                method: "POST",
                body: formData
            });

            const data = await parseApiJson(response);
            if (!response.ok || data.status !== "success") {
                const details = Array.isArray(data.details) ? data.details.join(" | ") : data.details;
                throw new Error(details ? `${data.error} (${details})` : (data.error || "Xử lý tệp CSV thất bại."));
            }

            const adaptedRows = (data.results || []).map(function (item) {
                const adapted = adaptResultForExistingUI(
                    {
                        prediction: item.top_group,
                        top_groups: item.top_groups,
                        top_careers: item.top_careers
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
                    top_careers: adapted.top_careers
                };
            });

            updateBatchKpisAndDisplay(adaptedRows);

            if (Array.isArray(data.skipped_errors) && data.skipped_errors.length > 0) {
                showBatchError(`Đã phân tích ${adaptedRows.length} dòng hợp lệ. Bỏ qua ${data.skipped_errors.length} dòng lỗi định dạng.`);
            }
        } catch (err) {
            console.error("Batch Predict Error:", err);
            const isNetworkErr = err instanceof TypeError || /failed to fetch/i.test(err && err.message || "");
            showBatchError(
                isNetworkErr
                    ? "Không thể kết nối tới máy chủ Flask (có thể 'python app.py' đã dừng hoặc IP mạng bị chặn). Hãy chạy 'python app.py' trong terminal và truy cập http://127.0.0.1:5000."
                    : (err.message || "Không thể kết nối đến máy chủ phân tích.")
            );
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
                })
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
                submitBatchCsv();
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
    // 5. KHỞI TẠO HỆ THỐNG (2 TAB: KHẢO SÁT CÁ NHÂN & CSV HÀNG LOẠT)
    // =========================================================================
    function init() {
        if (window.__CAREER_MAIN_JS_LOADED__) {
            return;
        }
        window.__CAREER_MAIN_JS_LOADED__ = true;
        window.__CAREER_API_ACTIVE__ = true;

        const form = document.getElementById("survey-form");
        if (form) {
            ensureClientControls(form);

            form.addEventListener("change", function () {
                showMessage("");
            });

            form.addEventListener("submit", function (event) {
                event.preventDefault();
                event.stopImmediatePropagation();
                submitSurvey(form);
            }, true);
        }

        initBatchTab();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
