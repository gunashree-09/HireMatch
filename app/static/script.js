// ============================================================
// HireMatch UI
// ============================================================

document.addEventListener("DOMContentLoaded", () => {

    // --------------------------------------------------------
    // Theme
    // --------------------------------------------------------

    const themeToggle = document.getElementById("themeToggle");

    const savedTheme =
        localStorage.getItem("hirematch-theme") || "dark";

    document.documentElement.setAttribute(
        "data-theme",
        savedTheme
    );

    updateThemeIcon(savedTheme);

    if (themeToggle) {

        themeToggle.addEventListener("click", () => {

            const current =
                document.documentElement.getAttribute("data-theme");

            const next =
                current === "dark" ? "light" : "dark";

            document.documentElement.setAttribute(
                "data-theme",
                next
            );

            localStorage.setItem(
                "hirematch-theme",
                next
            );

            updateThemeIcon(next);
        });
    }


    function updateThemeIcon(theme) {

        if (!themeToggle) return;

        themeToggle.innerHTML =
            theme === "dark" ? "☀️" : "🌙";

        themeToggle.setAttribute(
            "title",
            theme === "dark"
                ? "Switch to light mode"
                : "Switch to dark mode"
        );
    }


    // --------------------------------------------------------
    // Resume Upload
    // --------------------------------------------------------

    const fileInput =
        document.getElementById("resumeInput");

    const dropZone =
        document.getElementById("dropZone");

    const fileList =
        document.getElementById("fileList");

    const fileCount =
        document.getElementById("fileCount");

    let selectedFiles = [];


    if (fileInput && dropZone) {

        fileInput.addEventListener(
            "change",
            (event) => {

                addFiles(
                    Array.from(event.target.files)
                );

            }
        );


        dropZone.addEventListener(
            "dragover",
            (event) => {

                event.preventDefault();

                dropZone.classList.add(
                    "dragging"
                );
            }
        );


        dropZone.addEventListener(
            "dragleave",
            () => {

                dropZone.classList.remove(
                    "dragging"
                );
            }
        );


        dropZone.addEventListener(
            "drop",
            (event) => {

                event.preventDefault();

                dropZone.classList.remove(
                    "dragging"
                );

                addFiles(
                    Array.from(
                        event.dataTransfer.files
                    )
                );
            }
        );
    }


    function addFiles(files) {

        files.forEach(file => {

            const valid =
                file.type === "application/pdf" ||
                file.name.toLowerCase().endsWith(".txt");

            if (!valid) return;

            const alreadyExists =
                selectedFiles.some(
                    existing =>
                        existing.name === file.name &&
                        existing.size === file.size
                );

            if (!alreadyExists) {

                selectedFiles.push(file);
            }
        });

        renderFiles();

        updateFileInput();
    }


    function removeFile(index) {

        selectedFiles.splice(
            index,
            1
        );

        renderFiles();

        updateFileInput();
    }


    function renderFiles() {

        if (!fileList) return;

        fileList.innerHTML = "";

        if (selectedFiles.length === 0) {

            fileList.innerHTML = `
                <div class="empty-files">
                    No resumes selected yet
                </div>
            `;
        }

        selectedFiles.forEach(
            (file, index) => {

                const item =
                    document.createElement("div");

                item.className =
                    "file-chip";

                const size =
                    formatFileSize(file.size);

                item.innerHTML = `
                    <div class="file-icon">
                        PDF
                    </div>

                    <div class="file-info">
                        <span class="file-name">
                            ${escapeHtml(file.name)}
                        </span>

                        <span class="file-size">
                            ${size}
                        </span>
                    </div>

                    <button
                        type="button"
                        class="remove-file"
                        data-index="${index}"
                    >
                        ×
                    </button>
                `;

                fileList.appendChild(item);
            }
        );

        document
            .querySelectorAll(".remove-file")
            .forEach(button => {

                button.addEventListener(
                    "click",
                    () => {

                        removeFile(
                            Number(
                                button.dataset.index
                            )
                        );
                    }
                );
            });


        if (fileCount) {

            fileCount.textContent =
                selectedFiles.length;
        }
    }


    function updateFileInput() {

        if (!fileInput) return;

        const dataTransfer =
            new DataTransfer();

        selectedFiles.forEach(
            file => dataTransfer.items.add(file)
        );

        fileInput.files =
            dataTransfer.files;
    }


    function formatFileSize(bytes) {

        if (bytes < 1024) {

            return bytes + " B";
        }

        if (bytes < 1024 * 1024) {

            return (
                (bytes / 1024).toFixed(1)
                + " KB"
            );
        }

        return (
            (bytes / (1024 * 1024)).toFixed(1)
            + " MB"
        );
    }


    function escapeHtml(text) {

        const div =
            document.createElement("div");

        div.textContent = text;

        return div.innerHTML;
    }


    // --------------------------------------------------------
    // JD Character Counter
    // --------------------------------------------------------

    const jdInput =
        document.getElementById("jobDescription");

    const charCount =
        document.getElementById("charCount");


    if (jdInput && charCount) {

        function updateCounter() {

            charCount.textContent =
                jdInput.value.length + " characters";
        }

        jdInput.addEventListener(
            "input",
            updateCounter
        );

        updateCounter();
    }


    // --------------------------------------------------------
    // Preset Roles
    // --------------------------------------------------------

    const presetButtons =
        document.querySelectorAll(
            ".preset-role"
        );

    const presets = {

        "Software Engineer":
        `We are looking for a Software Engineer with experience in Python, SQL, REST APIs, Git, Docker and cloud technologies. Strong problem solving and software development skills are required.`,

        "Data Scientist":
        `We are looking for a Data Scientist with experience in Python, Pandas, NumPy, Scikit-learn, Machine Learning, SQL, data analysis and data visualization.`,

        "DevOps Engineer":
        `We are looking for a DevOps Engineer with experience in Linux, Docker, Kubernetes, AWS, CI/CD, Jenkins, Terraform and cloud infrastructure.`,

        "Frontend Developer":
        `We are looking for a Frontend Developer with experience in HTML, CSS, JavaScript, React, TypeScript and responsive web development.`
    };


    presetButtons.forEach(button => {

        button.addEventListener(
            "click",
            () => {

                const role =
                    button.dataset.role;

                if (
                    jdInput &&
                    presets[role]
                ) {

                    jdInput.value =
                        presets[role];

                    jdInput.dispatchEvent(
                        new Event("input")
                    );

                    presetButtons.forEach(
                        b =>
                            b.classList.remove(
                                "active"
                            )
                    );

                    button.classList.add(
                        "active"
                    );
                }
            }
        );
    });


    // --------------------------------------------------------
    // Screening Button
    // --------------------------------------------------------

    const form =
        document.getElementById(
            "screenForm"
        );

    const screenButton =
        document.getElementById(
            "screenButton"
        );


    if (form && screenButton) {

        form.addEventListener(
            "submit",
            (event) => {

                if (
                    !jdInput ||
                    !jdInput.value.trim()
                ) {

                    event.preventDefault();

                    alert(
                        "Please enter a job description."
                    );

                    return;
                }


                if (
                    selectedFiles.length === 0
                ) {

                    event.preventDefault();

                    alert(
                        "Please upload at least one resume."
                    );

                    return;
                }


                screenButton.disabled = true;

                screenButton.innerHTML = `
                    <span class="spinner"></span>
                    Screening candidates...
                `;
            }
        );
    }


    // --------------------------------------------------------
    // Results Page - Expand Cards
    // --------------------------------------------------------

    document
        .querySelectorAll(".expand-button")
        .forEach(button => {

            button.addEventListener(
                "click",
                () => {

                    const target =
                        document.getElementById(
                            button.dataset.target
                        );

                    if (!target) return;

                    target.classList.toggle(
                        "expanded"
                    );

                    button.textContent =
                        target.classList.contains(
                            "expanded"
                        )
                            ? "Hide details ↑"
                            : "View full analysis ↓";
                }
            );
        });


    // --------------------------------------------------------
    // Scroll Reveal
    // --------------------------------------------------------

    const observer =
        new IntersectionObserver(
            entries => {

                entries.forEach(entry => {

                    if (
                        entry.isIntersecting
                    ) {

                        entry.target.classList.add(
                            "visible"
                        );
                    }
                });
            },
            {
                threshold: 0.08
            }
        );


    document
        .querySelectorAll(".reveal")
        .forEach(element => {

            observer.observe(element);
        });

});


// --------------------------------------------------------
// Top-K Stepper
// --------------------------------------------------------

const topKNumber =
    document.getElementById("topKNumber");

const decreaseTopK =
    document.getElementById("decreaseTopK");

const increaseTopK =
    document.getElementById("increaseTopK");


if (
    topKNumber &&
    decreaseTopK &&
    increaseTopK
) {

    decreaseTopK.addEventListener(
        "click",
        () => {

            let value =
                parseInt(topKNumber.value) || 1;

            value--;

            if (value < 1) {
                value = 1;
            }

            topKNumber.value = value;
        }
    );


    increaseTopK.addEventListener(
        "click",
        () => {

            let value =
                parseInt(topKNumber.value) || 1;

            value++;

            if (value > 100) {
                value = 100;
            }

            topKNumber.value = value;
        }
    );


    topKNumber.addEventListener(
        "input",
        () => {

            let value =
                parseInt(topKNumber.value);

            if (isNaN(value)) {
                return;
            }

            if (value < 1) {
                topKNumber.value = 1;
            }

            if (value > 100) {
                topKNumber.value = 100;
            }
        }
    );
}