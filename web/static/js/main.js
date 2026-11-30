(function () {
    "use strict";

    const API_URL = "/api/predict";

  
    // 1. KHAI BÁO 14 CÂU LIKERT / RIASEC
  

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

  
    // 2. CSS CHO TIẾN ĐỘ VÀ KẾT QUẢ
  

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
                background: linear-gradient(
                    90deg,
                    #2563eb,
                    #10b981
                );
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
        `;

        document.head.appendChild(style);
    }

  
    // 3. TÌM SELECT DANH MỤC
 
    function findCategorySelect(fieldName) {

        const knownId = fieldName === "Đối tượng công việc"
            ? "select-work-object"
            : "select-environment";

        return document.getElementById(knownId) ||
            document.querySelector(
                'select[name="' + CSS.escape(fieldName) + '"]'
            );
    }

  
    // 4. ĐẾM SỐ CÂU ĐÃ HOÀN THÀNH
   
    function getAnsweredCount(form) {

        let count = 0;

        NUMERIC_FIELDS.forEach(function (field) {

            const checked = form.querySelector(
                'input[type="radio"][name="' +
                CSS.escape(field) +
                '"]:checked'
            );

            if (
                checked &&
                [1, 2, 3, 4, 5].includes(Number(checked.value))
            ) {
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

   
    // 5. CẬP NHẬT THANH TIẾN ĐỘ
 

    function updateProgress(form) {

        const count = getAnsweredCount(form);

        const percent = Math.round(
            (count / 16) * 100
        );

        const fill = document.getElementById(
            "career-progress-fill"
        );

        const text = document.getElementById(
            "career-progress-text"
        );

        if (fill) {
            fill.style.width = percent + "%";
        }

        if (text) {
            text.textContent =
                count + "/16 câu (" + percent + "%)";
        }

        return count;
    }

    
    // 6. KIỂM TRA FORM
   
    function validateSurvey(form) {

        const missing = [];

        NUMERIC_FIELDS.forEach(function (field) {

            const checked = form.querySelector(
                'input[type="radio"][name="' +
                CSS.escape(field) +
                '"]:checked'
            );

            if (
                !checked ||
                ![1, 2, 3, 4, 5].includes(Number(checked.value))
            ) {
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


    // 7. THU THẬP DỮ LIỆU
   
    function collectProfile(form) {

        const profile = {};

        NUMERIC_FIELDS.forEach(function (field) {

            const checked = form.querySelector(
                'input[type="radio"][name="' +
                CSS.escape(field) +
                '"]:checked'
            );

            profile[field] = Number(checked.value);
        });

        CATEGORY_FIELDS.forEach(function (field) {

            const select = findCategorySelect(field);

            profile[field] = select.value;
        });

        return profile;
    }

  
    // 8. TẠO GIAO DIỆN TIẾN ĐỘ VÀ CHỌN THUẬT TOÁN
  
    function ensureClientControls(form) {

        addClientStyles();

        const questions =
            form.querySelector(".survey-questions") || form;

        if (!document.getElementById("career-progress-box")) {

            const progress = document.createElement("section");

            progress.id = "career-progress-box";
            progress.className = "career-progress-box";

            progress.innerHTML = `
                <div class="career-progress-heading">
                    <strong>Tiến độ khảo sát</strong>

                    <strong id="career-progress-text">
                        0/16 câu (0%)
                    </strong>
                </div>

                <div class="career-progress-track">
                    <div
                        class="career-progress-fill"
                        id="career-progress-fill">
                    </div>
                </div>
            `;

            questions.prepend(progress);
        }

        if (!document.getElementById("career-model-select")) {

            const modelBox = document.createElement("div");

            modelBox.className = "career-model-box";

            modelBox.innerHTML = `
                <label for="career-model-select">
                    Thuật toán dự đoán:
                </label>

                <select id="career-model-select">
                    <option value="id3">
                        ID3 - Cây quyết định
                    </option>

                    <option value="naive_bayes">
                        Naive Bayes - Xác suất Bayes
                    </option>
                </select>
            `;

            document.getElementById(
                "career-progress-box"
            ).insertAdjacentElement(
                "afterend",
                modelBox
            );
        }

        if (!document.getElementById("career-client-message")) {

            const message = document.createElement("p");

            message.id = "career-client-message";
            message.className = "career-client-message";

            message.setAttribute("role", "alert");

            document.querySelector(
                ".career-model-box"
            ).insertAdjacentElement(
                "afterend",
                message
            );
        }
    }

    // 9. HIỂN THỊ THÔNG BÁO

    function showMessage(message) {

        const element = document.getElementById(
            "career-client-message"
        );

        if (element) {
            element.textContent = message || "";
        }
    }

 
    // 10. BẢO VỆ HTML
    

    function escapeHTML(value) {

        return String(value ?? "").replace(
            /[&<>"']/g,
            function (char) {

                return {
                    "&": "&amp;",
                    "<": "&lt;",
                    ">": "&gt;",
                    '"': "&quot;",
                    "'": "&#39;"
                }[char];
            }
        );
    }
    // 11. HIỂN THỊ LUẬT GIẢI THÍCH

    function renderExplanation(result, model) {

        const container = document.getElementById(
            "survey-result-content"
        );

        if (!container) return;

        const old = document.getElementById(
            "career-explanation"
        );

        if (old) old.remove();

        const explanation = result.explanation || {};

        let body = "";

        // ID3
        if (model === "id3") {

            const path = Array.isArray(explanation.path)
                ? explanation.path
                : [];

            const conditions = path.map(function (step) {

                const label =
                    FEATURE_LABELS[step.feature] ||
                    step.feature;

                return `
                    <li>
                        <strong>${escapeHTML(label)}</strong>:
                        ${escapeHTML(step.value)}
                    </li>
                `;
            }).join("");

            body = `
                <div class="career-rule">
                    <strong>Luật quyết định IF - THEN</strong>

                    <p>
                        ${escapeHTML(
                            explanation.rule ||
                            "Backend chưa trả về luật giải thích."
                        )}
                    </p>
                </div>

                ${
                    path.length
                        ? `
                            <p>
                                <strong>
                                    Đường đi trong cây quyết định:
                                </strong>
                            </p>

                            <ol>${conditions}</ol>
                        `
                        : ""
                }
            `;

        } else {

            // NAIVE BAYES

            const features = Array.isArray(
                explanation.top_features
            )
                ? explanation.top_features
                : [];

            const rows = features.map(function (item) {

                const value = Number(item.log_odds);

                const positive = value >= 0;

                const label =
                    FEATURE_LABELS[item.feature] ||
                    item.feature;

                return `
                    <div class="career-feature-row">

                        <span>
                            ${escapeHTML(label)}

                            <small>
                                (Giá trị:
                                ${escapeHTML(item.value)})
                            </small>
                        </span>

                        <span class="${
                            positive
                                ? "career-positive"
                                : "career-negative"
                        }">

                            ${
                                positive ? "+" : ""
                            }${
                                Number.isFinite(value)
                                    ? value.toFixed(4)
                                    : "—"
                            }

                        </span>

                    </div>
                `;

            }).join("");

            body = `
                <p>
                    Naive Bayes phân tích xác suất
                    dựa trên các đặc trưng đầu vào.
                </p>

                <p>
                    Các đặc trưng đóng góp nổi bật:
                </p>

                ${
                    rows ||
                    "<p>Không có dữ liệu giải thích.</p>"
                }
            `;
        }

        const section = document.createElement("section");

        section.id = "career-explanation";
        section.className = "career-explanation";

        section.innerHTML = `
            <h3>Vì sao hệ thống đưa ra kết quả này?</h3>
            ${body}
        `;

        container.appendChild(section);
    }

    // CHUYỂN DỮ LIỆU CHO GIAO DIỆN KẾT QUẢ

    function adaptResultForExistingUI(apiResult, profile) {

        const groups = (
            apiResult.top_groups || []
        ).map(function (item) {

            return {
                code: item.label,
                name: item.name,
                pct: Number(item.probability || 0) * 100
            };
        });

        let careers = [];

        if (
            window.CareerUI &&
            typeof window.CareerUI.buildTop5Careers === "function"
        ) {

            careers = window.CareerUI.buildTop5Careers(
                groups,
                profile["Đối tượng công việc"]
            );
        }

        return {
            top_group: apiResult.prediction,
            group_probabilities: groups,
            top_careers: careers,
            work_object: profile["Đối tượng công việc"],
            environment: profile["Môi trường"]
        };
    }

  
    //  GỬI DỮ LIỆU ĐẾN BACKEND
  

    async function submitSurvey(form) {

        if (isSubmitting) return;

        const missing = validateSurvey(form);

        // Kiểm tra câu hỏi còn thiếu
        if (missing.length > 0) {

            showMessage(
                "Bạn chưa hoàn thành " +
                missing.length +
                " mục: " +
                missing.join(", ")
            );

            const first = missing[0];

            const target = form.querySelector(
                'input[name="' +
                CSS.escape(first) +
                '"], select[name="' +
                CSS.escape(first) +
                '"]'
            ) || findCategorySelect(first);

            if (target) {

                target.focus({
                    preventScroll: true
                });

                target.scrollIntoView({
                    behavior: "smooth",
                    block: "center"
                });
            }

            return;
        }

        const profile = collectProfile(form);

        const modelSelect = document.getElementById(
            "career-model-select"
        );

        const model = modelSelect
            ? modelSelect.value
            : "id3";

        const payload = {
            ...profile,
            model: model
        };

        const submitButton = form.querySelector(
            'button[type="submit"], input[type="submit"]'
        );

        let originalText = "";

        if (submitButton) {

            originalText =
                submitButton.tagName === "INPUT"
                    ? submitButton.value
                    : submitButton.textContent;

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

            // FETCH API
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

                const details = Array.isArray(data.details)
                    ? data.details.join(" ")
                    : data.details;

                throw new Error(
                    details ||
                    data.error ||
                    "Dự đoán thất bại."
                );
            }

            console.log(
                "Kết quả API:",
                data
            );

            // Chuyển kết quả cho giao diện hiện có
            const uiResult = adaptResultForExistingUI(
                data,
                profile
            );

            if (
                window.CareerUI &&
                typeof window.CareerUI.renderSurveyResult === "function"
            ) {

                window.CareerUI.renderSurveyResult(
                    uiResult
                );

            } else {

                throw new Error(
                    "Không tìm thấy CareerUI.renderSurveyResult."
                );
            }

            // Hiển thị giải thích
            renderExplanation(data, model);

        } catch (error) {

            console.error(
                "Career API Error:",
                error
            );

            showMessage(
                error.message ||
                "Không thể kết nối đến Flask."
            );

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
   
    // KHỞI TẠO HỆ THỐNG
   
    function init() {

        const form = document.getElementById(
            "survey-form"
        );

        if (!form) {

            console.warn(
                "Không tìm thấy form survey-form."
            );

            return;
        }

        window.__CAREER_API_ACTIVE__ = true;

        // Vô hiệu hóa input model cũ nếu có
        const oldModel = document.getElementById(
            "survey-model-mode"
        );

        if (oldModel) {
            oldModel.disabled = true;
        }

        // Tạo giao diện
        ensureClientControls(form);

        // Khởi tạo tiến độ
        updateProgress(form);

        // Cập nhật khi người dùng trả lời
        form.addEventListener("change", function () {

            updateProgress(form);

            showMessage("");
        });

        // Bắt sự kiện submit
        form.addEventListener(
            "submit",
            function (event) {

                event.preventDefault();

                event.stopImmediatePropagation();

                submitSurvey(form);
            },
            true
        );

        console.log(
            "Career Classification main.js initialized."
        );
    }

    if (document.readyState === "loading") {

        document.addEventListener(
            "DOMContentLoaded",
            init
        );

    } else {

        init();
    }

})();

