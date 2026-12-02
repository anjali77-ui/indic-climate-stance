
const comment = document.getElementById("comment");
const counter = document.getElementById("char-count");
const clearBtn = document.getElementById("clear-btn");
const analyzeBtn = document.getElementById("analyze-btn");
const result = document.getElementById("result");

comment.addEventListener("input", () => {
    counter.textContent = comment.value.length + " characters";
});

clearBtn.addEventListener("click", () => {
    comment.value = "";
    counter.textContent = "0 characters";
    result.classList.add("hidden");
});

analyzeBtn.addEventListener("click", async () => {
    const text = comment.value.trim();

    result.classList.remove("hidden");

    if (!text) {
        result.textContent = "Please enter a comment first.";
        return;
    }

    result.textContent = "Analyzing...";

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({text: text})
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        result.textContent =
            "Prediction: " + data.prediction +
            " | Confidence: " + data.confidence + "%";

    } catch (error) {
        result.textContent = "Backend error: " + error.message;
    }
});
